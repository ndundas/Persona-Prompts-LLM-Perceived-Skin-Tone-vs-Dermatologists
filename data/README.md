# Data

The study data in this folder (the CSV files) are licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). If you reuse them, please cite the associated paper (see `CITATION.cff`).

`monk_scale.png` is the Monk Skin Tone Scale reference shown to the LLMs and dermatologists; it is not study data and is included so the collection script can run. Credit: Monk Skin Tone Scale by Ellis Monk, released by Google (https://skintone.google) under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). It is third-party material, not part of our study data.

## `long_df.csv`: 3,396 valid ratings

| Column | Description |
|---|---|
| `image_name` | Synthetic face image file |
| `model` | `GPT`, `Claude`, `Llama` or `Gemini` |
| `condition` | Prompt condition: `baseline` or one of 11 personas |
| `rating` | Monk Skin Tone rating, 1 (lightest) to 10 (darkest) |
| `confidence` | Self-reported confidence, 1 to 7 |
| `rationale` | Free-text rationale parsed from the response |
| `raw_response` | Full response text |
| `source_column` | Column in `raw_llm_responses.csv` |

## `rejected_responses.csv`: 60 responses with no parsable rating

Has `image_name`, `model`, `condition`, `raw_response` and `source_column` as above, plus `rejection_type`:

- `model_declined`: the model returned text with no rating (57 responses).
- `api_error`: the call failed and was logged as `ERROR` (3 responses, all Gemini).

## `bcd_annotations.csv`: dermatologist reference for 72 images

| Column | Description |
|---|---|
| `image_name` | Synthetic face image file |
| `annotator_a`, `annotator_b` | Independent ratings from two board-certified dermatologists |
| `tie_breaker` | Resolving rating where the two differed; blank if they agreed |
| `final_rating` | Reference used in all analyses |

The annotators agreed on 39 images. Where they differed by one unit (29 images), `tie_breaker` is a third annotator's rating. Where they differed by two units (4 images), `tie_breaker` is the midpoint of the two ratings.

## `raw_llm_responses.csv`: unparsed responses

One row per image and one column per model and condition, as written by `scripts/query_llms.py`, with the local `image_path` column removed. It has 73 rows because the Monk scale image was also in the image folder and was rated as if it were a face; `scripts/build_long_df.py` removes those rows. Raw column names keep the collection-time spelling `cultural_asain`, which the analysis tables correct to `cultural_asian`.
