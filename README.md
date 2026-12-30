# Persona-Based Prompt Sensitivity and Systematic Bias in Large Language Models Perceived Skin Tone Annotation Compared to Dermatologists

Code and data for the paper's analysis of whether persona prompts change how four multimodal large language models (GPT, Claude, Llama, Gemini) rate skin tone on the Monk Skin Tone scale, compared with board-certified dermatologists, across 72 synthetic faces.

## Contents

| Path | Purpose |
|---|---|
| `skin_tone_analysis.ipynb` | Main analysis; reproduces the statistics, figures and tables |
| `data/` | Study data, documented in `data/README.md` |
| `src/` | Plotting and rationale-feature functions used by the notebook |
| `scripts/build_long_df.py` | Parses raw responses into `data/long_df.csv` and `data/rejected_responses.csv` |
| `scripts/query_llms.py` | Data collection, including all prompts (the prompt codebook) |
| `results/` | Tables, figures, Source Data and software versions from the final run |

The 72 synthetic face images are not included in this repository; contact the authors for access. The notebook does not need them.

## System requirements

- Python 3.13 and R 4.4 or later. Package versions are pinned in `requirements.txt` and `install_r_packages.R`.
- Tested on macOS 26 (Apple silicon) with Python 3.13.3 and R 4.4.2. No special hardware is needed.

## Installation of Packages

Takes about 5 minutes on a typical computer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
Rscript install_r_packages.R
```

## Running the analysis

```bash
jupyter nbconvert --to notebook --execute --inplace skin_tone_analysis.ipynb
```

The full run takes about two minutes. It writes to `results/tables/`, `results/figures/` (PDF, PNG and 600-dpi TIFF) and `results/source_data/` (the values plotted in each figure panel). Section 11 compares the computed values with those reported in the paper, saves the comparison to `results/tables/reproducibility_check.csv`, and stops with an error if any disagree.

To rebuild the analysis tables from the raw responses:

```bash
python scripts/build_long_df.py
```

## Repeating data collection

This needs API keys and incurs provider costs. Model outputs can change over time, so a new run will not exactly match the published data, which were collected on 13-14 September 2026 from `gpt-5`, `claude-haiku-4-5`, `meta-llama/llama-4-maverick` and `gemini-3.8-flash`.

```bash
cp scripts/keys.env.example keys.env   # then add your keys
pip install anthropic openai google-genai httpx pillow python-dotenv
python scripts/query_llms.py --image-dir ../images
```

## Where each paper item is produced

| Paper item | Output |
|---|---|
| Table 1a–b | `results/tables/table_1a_alpha_within_model.csv`, `table_1b_alpha_within_persona.csv` |
| Table 2 | `results/tables/table_2_agreement_with_reference.csv` |
| Figure 2 | `results/figures/figure_2_emms_by_persona.*` |
| Figure 3 | `results/figures/figure_3_persona_minus_baseline.*` |
| Figure 4a–b | `results/figures/figure_4a_emm_deviation_from_reference.*`, `figure_4b_weighted_kappa.*` |
| Figure S1a–c | `results/figures/figure_S1a_hedging.*`, `figure_S1b_persona_references.*`, `figure_S1c_sentiment.*` |
| Table S3 | `results/tables/table_S3_likelihood_ratio_tests.csv` |
| Table S4 | `results/tables/table_S4_persona_reference_patterns.csv` (full regular expressions) |
| Table S5a–b | `results/tables/table_S5a_rationale_features_vs_disagreement.csv`, `table_S5b_confidence_vs_disagreement.csv` |

Figure 1 and Tables S1–S2 are not computed from the data.

## License

Code is released under the MIT License (`LICENSE`). Data are released under CC BY 4.0 (`data/README.md`).
