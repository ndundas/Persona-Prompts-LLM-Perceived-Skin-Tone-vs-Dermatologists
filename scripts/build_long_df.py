"""Parse raw LLM responses into the analysis tables used by the notebook.

Input:   data/raw_llm_responses.csv (one row per image, one column per model x condition)
Outputs: data/long_df.csv            one row per valid rating (the notebook's input)
         data/rejected_responses.csv one row per response with no parsable Monk rating

Run from anywhere: python scripts/build_long_df.py
"""
import re
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MODELS = ["GPT", "Claude", "Llama", "Gemini"]
# The Monk scale itself was also present in the image folder during the run, so it
# was rated as if it were a face. These rows are not annotations.
EXCLUDED_IMAGES = ["monk_scale.png"]
# The data collection labelled the Asian persona "cultural_asain"; the raw column
# names keep that spelling and the analysis tables correct it.
CONDITION_FIXES = {"cultural_asain": "cultural_asian"}


def parse_llm_response(text):
    """Return (monk_rating, confidence, rationale); each is None if absent."""
    if not isinstance(text, str):
        return None, None, None
    rating = re.search(r"Monk Rating:[\s\*\[]*(\d+)", text, re.IGNORECASE)
    if rating is None:
        rating = re.search(r"(?:Monk|Rating):[\s\*\[]*(\d+)", text, re.IGNORECASE)
    confidence = re.search(r"Confidence:[\s\*\(\[]*(\d+)[\s\*\)\]]*", text, re.IGNORECASE)
    rationale = re.search(r"Rationale:[\s\*\[]*(.*)", text, re.IGNORECASE | re.DOTALL)
    return (
        int(rating.group(1)) if rating else None,
        int(confidence.group(1)) if confidence else None,
        rationale.group(1).strip().rstrip("*] \n") if rationale else None,
    )


def build_long_df(raw: pd.DataFrame) -> pd.DataFrame:
    """Reshape wide responses (MODEL_Variation_condition columns) to one row per response."""
    records = []
    for col in raw.columns.drop("image_name"):
        model, _, condition = col.split("_", 2)
        if model not in MODELS:
            continue
        for image_name, response in zip(raw["image_name"], raw[col]):
            rating, confidence, rationale = parse_llm_response(response)
            records.append({
                "image_name": image_name,
                "model": model,
                "condition": CONDITION_FIXES.get(condition, condition),
                "rating": rating,
                "confidence": confidence,
                "rationale": rationale,
                "raw_response": response,
                "source_column": col,
            })
    long_df = pd.DataFrame(records)
    long_df[["rating", "confidence"]] = long_df[["rating", "confidence"]].apply(pd.to_numeric, errors="coerce")
    return long_df[~long_df["image_name"].isin(EXCLUDED_IMAGES)]


def main():
    long_df = build_long_df(pd.read_csv(DATA_DIR / "raw_llm_responses.csv"))
    no_rating = long_df["rating"].isna()

    rejected = long_df.loc[no_rating, ["image_name", "model", "condition", "raw_response", "source_column"]].copy()
    # Failed API calls were logged as "ERROR"; everything else is a response from the model.
    rejected["rejection_type"] = rejected["raw_response"].eq("ERROR").map({True: "api_error", False: "model_declined"})
    rejected.to_csv(DATA_DIR / "rejected_responses.csv", index=False)

    long_df[~no_rating].to_csv(DATA_DIR / "long_df.csv", index=False)
    print(f"{(~no_rating).sum()} valid ratings; {no_rating.sum()} rejected responses")


if __name__ == "__main__":
    main()
