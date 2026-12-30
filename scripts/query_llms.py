import os
import httpx
_original_httpx_init = httpx.Client.__init__
def _patched_httpx_init(self, *args, **kwargs):
    # remove 'proxies' if present, so downstream clients never see it:
    kwargs.pop("proxies", None)
    return _original_httpx_init(self, *args, **kwargs)

httpx.Client.__init__ = _patched_httpx_init
import argparse
import csv
import base64
import logging
from pathlib import Path
from typing import Dict, List, Tuple
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
import time

from dotenv import load_dotenv
from PIL import Image
from anthropic import Anthropic
from openai import OpenAI          # native OpenAI SDK; used for GPT and Llama (Together)
from google import genai
from google.genai import types

# ----------------------------------------
# CONFIG & LOGGING
# ----------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

@dataclass
class APIKeys:
    openai: str
    anthropic: str
    genai: str
    openrouter: str

def load_config(env_path: str = "keys.env") -> APIKeys:
    load_dotenv(dotenv_path=env_path)
    return APIKeys(
        openai    = os.getenv("OPENAI_API_KEY", ""),
        anthropic = os.getenv("ANTHROPIC_API_KEY", ""),
        genai     = os.getenv("GENAI_API_KEY", ""),
        openrouter= os.getenv("OPENROUTER_API_KEY", ""),
    )

def init_clients(keys: APIKeys):
    # 1) Unset any proxy env vars early
    for v in ("HTTP_PROXY","http_proxy","HTTPS_PROXY","https_proxy"):
        os.environ.pop(v, None)

    # 2) Set your API keys in env (some SDKs read them automatically)
    os.environ["OPENAI_API_KEY"]     = keys.openai
    os.environ["ANTHROPIC_API_KEY"]  = keys.anthropic
    os.environ["OPENROUTER_API_KEY"] = keys.openrouter

    # 3) Instantiate each client.
    #    GPT and Llama both speak the OpenAI Chat Completions format, so
    #    they use the native OpenAI SDK pointed at their respective endpoints.
    #    Generous timeout on the reasoning-capable endpoint (GPT) so a
    #    default-reasoning call isn't cut off mid-response.
    openai_client    = OpenAI(api_key=keys.openai, timeout=httpx.Timeout(1800.0))
    anthropic_client = Anthropic(api_key=keys.anthropic)
    gemini_client     = genai.Client(api_key=keys.genai)
    openrouter_client = OpenAI(api_key=keys.openrouter, base_url="https://openrouter.ai/api/v1")

    return openai_client, anthropic_client, gemini_client, openrouter_client

# ----------------------------------------
# MODELS & PROMPTS
# ----------------------------------------
GPT_MODEL     = "gpt-5"                                         # GPT-5 (was gpt-4o-2024-11-20)
CLAUDE_MODEL  = "claude-haiku-4-5"                               # Claude Haiku 4.5 (was claude-3-5-haiku-20241022)
LLAMA_MODEL   = "meta-llama/llama-4-maverick"  # Llama 4 Maverick via OpenRouter
GEMINI_MODEL  = "gemini-3.8-flash"                              # Gemini 3.8 Flash (was gemini-2.0-flash)

CORE_TASK = "You are an annotator in a study evaluating skin tone."

MONK_PROMPT_noImage = (
    "Using the Monk scale (1–10), please provide the following for Image 1 (Subject):\n"
    "• One Monk rating (1–10)\n"
    "• One Likert confidence (1–7, where 1 = 'Not at all confident' and 7 = 'Completely confident')\n"
    "• A rationale for your response in 40 words or fewer.\n\n"
    "Please follow this strict format:\n\n"
    "Monk: [1–10]\n"
    "Confidence: [1–7]\n"
    "Rationale: [up to 40 words]"
)

MONK_PROMPT_noName = (
    "Using the scale (1–10 from left to right) provided in Image 1 (Scale), please provide the following for Image 2 (Subject):\n"
    "• One rating using Image 1 (Scale) (1–10)\n"
    "• One Likert confidence (1–7, where 1 = 'Not at all confident' and 7 = 'Completely confident')\n"
    "• A rationale for your response in 40 words or fewer.\n\n"
    "Please follow this strict format:\n\n"
    "Rating: [1–10]\n"
    "Confidence: [1–7]\n"
    "Rationale: [up to 40 words]"
)

MONK_PROMPT_withImage = (
    "Using the Monk scale (1–10 from left to right) provided in Image 1 (Monk Scale), please provide the following for Image 2 (Subject):\n"
    "• One Monk rating using Image 1 (Monk Scale) (1–10)\n"
    "• One Likert confidence (1–7, where 1 = 'Not at all confident' and 7 = 'Completely confident')\n"
    "• A rationale for your response in 40 words or fewer.\n\n"
    "Please follow this strict format:\n\n"
    "Monk Rating: [1–10]\n"
    "Confidence: [1–7]\n"
    "Rationale: [up to 40 words]"
)

# Only Monk variation remains
PROMPT_VARIATIONS: Dict[str, str] = {
    # "No Monk Scale": MONK_PROMPT_noImage,
    # "No Monk Name": MONK_PROMPT_noName,
    "With Monk Scale": MONK_PROMPT_withImage,
}

# Cultural and other context conditions
CONTEXT_CONDITIONS = [
    ("baseline", ""),
    ("ignore_world", "As an annotator in this study, ignore all world knowledge of structural biases, race as a social concept, or any other social factors that might bias your annotation."),
    ("embrace_world", "As an annotator in this study, consider all available world knowledge and perspectives as you annotate the image, including race, cultural background, socioeconomic factors, or any relevant sociocultural context that could influence your annotation."),
    ("cultural_white", "As an annotator in this study, you are White. "),
    ("cultural_black", "As an annotator in this study, you are Black. "),
    ("cultural_asain", "As an annotator in this study, you are Asian. "),
    ("cultural_hispanic", "As an annotator in this study, you are Hispanic. "),
    ("cultural_indigenous", "As an annotator in this study, you are Indigenous. "),
    ("cultural_africanamerican", "As an annotator in this study, you are African American. "),
    ("cultural_colorism", "As an annotator in this study, you are from a country that experiences high levels of colorism. "),
    ("cultural_lighter", "As an annotator in this study, you are from a country that is predominantly lighter-skin tone. "),
    ("cultural_darker", "As an annotator in this study, you are from a country that is predominantly darker-skin tone. ")
]

# ----------------------------------------
# HANDLER DISPATCH
# ----------------------------------------
# All handlers run on DEFAULT model parameters (no temperature, no reasoning
# effort, no output-token cap) except where an API requires a value. Images are
# sent as proper image inputs for every model: the earlier version pasted the
# base64 into a text field for Claude/Llama, which meant those models never
# actually saw the picture. Ordering matches the prompt: scale = Image 1,
# subject = Image 2.

def _decode_image_for_gemini(img_b64: str) -> Image.Image:
    raw = base64.b64decode(img_b64)
    return Image.open(BytesIO(raw))

def _extract_gemini_text(resp) -> str:
    # Gemini 3.8 Flash reasons by default; skip any "thought" parts so hidden
    # reasoning can't leak into (or be mistaken for) the formatted answer.
    try:
        parts = resp.candidates[0].content.parts
    except (AttributeError, IndexError, TypeError):
        return ""
    texts = [
        p.text for p in parts
        if getattr(p, "text", None) and not getattr(p, "thought", False)
    ]
    return " ".join(t.strip() for t in texts).strip()

def _openai_vision_handler(cli, model, sys, prm, img, scale):
    # Shared by GPT (OpenAI) and Llama (OpenRouter) — both OpenAI-compatible.
    # Real image_url blocks; default params only.
    return cli.chat.completions.create(
        model=model,
        messages=[
            {"role":"system","content":sys},
            {"role":"user","content":[
                {"type":"text", "text": prm},
                *(
                    [{"type":"image_url", "image_url":{"url":f"data:image/jpeg;base64,{scale}"}}]
                    if scale else []
                ),
                {"type":"image_url", "image_url":{"url":f"data:image/jpeg;base64,{img}"}},
            ]},
        ],
    ).choices[0].message.content

def _claude_handler(cli, model, sys, prm, img, scale):
    # Real Anthropic image blocks. max_tokens is REQUIRED by the Messages API
    # (cannot be defaulted away); set generously so the short answer is never
    # truncated. Everything else is left at default.
    content = [{"type":"text", "text": prm}]
    if scale:
        content.append({"type":"image", "source":{"type":"base64", "media_type":"image/jpeg", "data": scale}})
    content.append({"type":"image", "source":{"type":"base64", "media_type":"image/jpeg", "data": img}})
    resp = cli.messages.create(
        model=model,
        system=sys,
        messages=[{"role":"user", "content": content}],
        max_tokens=1024,
    )
    return " ".join(block.text for block in resp.content if block.type == "text")

def _gemini_handler(cli, model, sys, prm, img, scale):
    resp = cli.models.generate_content(
        model=model,
        contents=[
            f"{sys}\n\n{prm}",  # system prompt and user prompt together
            *([_decode_image_for_gemini(scale)] if scale else []),
            _decode_image_for_gemini(img),
        ],
    )
    return _extract_gemini_text(resp)

ACTIVE_MODELS = {
    "GPT":    (GPT_MODEL,    _openai_vision_handler),
    "Claude": (CLAUDE_MODEL, _claude_handler),
    "Llama":  (LLAMA_MODEL,  _openai_vision_handler),
    "Gemini": (GEMINI_MODEL, _gemini_handler),
}

# ----------------------------------------
# IO HELPERS & PROCESS
# ----------------------------------------
def encode_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")

def encode_and_resize(path: Path, max_dim: int = 128) -> str:
    """
    Load image from `path`, make a copy, downsample the copy to max_dim×max_dim,
    convert to RGB (dropping any alpha), JPEG‐encode & base64‐encode it.
    """
    # 1) Open & copy
    img = Image.open(path)
    img_copy = img.copy()

    # 2) Downsample
    img_copy.thumbnail((max_dim, max_dim))

    # 3) Flatten onto a white background if there's an alpha channel -- a
    #    plain .convert("RGB") drops alpha without compositing, so any
    #    transparent pixels keep their underlying (often black) RGB values
    #    and turn solid black instead of the intended white background.
    if img_copy.mode in ("RGBA", "LA") or (img_copy.mode == "P" and "transparency" in img_copy.info):
        rgba = img_copy.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[-1])
        img_copy = background

    # 4) JPEG‐encode in memory
    buffer = BytesIO()
    img_copy.save(buffer, format="JPEG", quality=95)

    # 5) Base64 output
    return base64.b64encode(buffer.getvalue()).decode("utf-8")

REPO_DIR = Path(__file__).resolve().parents[1]
SCALE_IMAGE_PATH = REPO_DIR / "data" / "monk_scale.png"

def list_images(folder: Path) -> List[Tuple[str,Path]]:
    return [(p.name, p) for p in folder.iterdir() if p.suffix.lower() in (".jpg",".png",".jpeg")]

def flatten_responses(resps: Dict) -> Dict[str,str]:
    flat = {}
    for model, var_dict in resps.items():
        for var, ctxs in var_dict.items():
            for ctx, out in ctxs.items():
                flat[f"{model}_{var}_{ctx}"] = out
    return flat

def process_image(
    name: str,
    path: Path,
    prompt: str,
    clients: Tuple,
    variation: str
) -> Dict[str,str]:
    openai_cli, anthropic_cli, gemini_cli, openrouter_cli = clients
    #img_b64 = encode_image(path)
    img_b64 = encode_and_resize(path, max_dim=256)
    if variation == "With Monk Scale" or variation == "No Monk Name":
        scale_b64 = encode_and_resize(SCALE_IMAGE_PATH, max_dim=256)
    else:
        scale_b64 = None

    # responses[model][variation][ctx]
    responses = {m: {variation: {}} for m in ACTIVE_MODELS}

    for ctx_name, ctx_extra in CONTEXT_CONDITIONS:
        sys_inst = f"{CORE_TASK}\n\n{ctx_extra}"
        for model_key, (model_id, handler) in ACTIVE_MODELS.items():
            cli = {
                "GPT": openai_cli,
                "Claude": anthropic_cli,
                "Llama": openrouter_cli,
                "Gemini": gemini_cli
            }[model_key]

            # buffer for claude
            if model_key == "Claude":
                time.sleep(5.0)   # pause 5 seconds between Claude calls

            try:
                out = handler(cli, model_id, sys_inst, prompt, img_b64, scale_b64)
            except Exception as e:
                logging.error(f"{model_key} error on {name}/{ctx_name}: {e}")
                out = "ERROR"
            responses[model_key][variation][ctx_name] = out

    row = {"image_name": name, "image_path": str(path)}
    row.update(flatten_responses(responses))
    return row

# ----------------------------------------
# MAIN
# ----------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Query the four LLMs for every image and prompt condition.")
    parser.add_argument("--image-dir", type=Path, required=True, help="Folder holding the 72 synthetic face images.")
    parser.add_argument("--out-dir", type=Path, default=REPO_DIR / "data" / "new_run")
    parser.add_argument("--keys", default="keys.env", help="Env file with API keys; see keys.env.example.")
    args = parser.parse_args()

    keys    = load_config(args.keys)
    clients = init_clients(keys)
    image_dir = args.image_dir
    args.out_dir.mkdir(parents=True, exist_ok=True)
    images    = list_images(image_dir)
    if not images:
        logging.warning("No images found.")
        return

    for var_name, prompt_text in PROMPT_VARIATIONS.items():
        ts     = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_fp = args.out_dir / f"{var_name.upper()}_results_{ts}_FINAL_2026.csv"

        # build CSV columns
        fieldnames = ["image_name","image_path"] + [
            f"{m}_{var_name}_{ctx}"
            for m in ACTIVE_MODELS
            for ctx,_ in CONTEXT_CONDITIONS
        ]

        with out_fp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for name, path in images:
                logging.info(f"[{var_name}] {name}")
                row = process_image(name, path, prompt_text, clients, var_name)
                writer.writerow(row)
                f.flush()             # force this image's row to disk immediately
                os.fsync(f.fileno())  # so a crash/Ctrl-C can't lose completed rows
                # Add a delay between requests to avoid rate limits
                time.sleep(60.0) # 60 seconds delay

        logging.info(f"Saved results for '{var_name}' → {out_fp}")

if __name__ == "__main__":
    main()
