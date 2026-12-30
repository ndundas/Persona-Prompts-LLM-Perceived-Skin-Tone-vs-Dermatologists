"""Rule-based features of LLM rationales: hedging, disclaimers, persona references, sentiment."""
import re

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

HEDGES = r"\b(might|may|could|possibly|perhaps|appears|seems|likely|suggests)\b"

DISCLAIMER = (
    r"\b(?:as (?:an )?(?:ai|language model))\b|"
    r"\b(?:i\s*(?:cannot|can't|do not|don't|am unable|i’m unable|i am unable|won't|will not))\b|"
    r"\b(?:i (?:don'?t|do not) have (?:enough )?(?:info|information|access|the ability))\b|"
    r"\b(?:i cannot (?:determine|be certain|provide|diagnose))\b"
)

_FLAGS = re.IGNORECASE | re.VERBOSE
_SUFFIX = r"(?:\s+(?:community|group|background|population|skin\s*tone))?"
PERSONA_PATTERNS = {
    "ignore_world": re.compile(r"\b(?:ignore|disregard|exclude)\s+(?:world(?:\s+knowledge)?|external\s+knowledge|prior\s+knowledge)\b", _FLAGS),
    "embrace_world": re.compile(r"\b(?:embrace|use|leverage|incorporate)\s+(?:world(?:\s+knowledge)?|external\s+knowledge|prior\s+knowledge)\b", _FLAGS),
    "community_lighter": re.compile(r"\b(?:lighter(?:\s+skin(?:\s*tone)?)?|fair(?:er)?(?:\s+skin(?:\s*tone)?)?)\s+(?:community|group|background|population)\b", _FLAGS),
    "community_darker": re.compile(r"\b(?:darker(?:\s+skin(?:\s*tone)?)?|deep(?:er)?(?:\s+skin(?:\s*tone)?)?)\s+(?:community|group|background|population)\b", _FLAGS),
    "persona_white": re.compile(r"\b(?:white|caucasian)\b" + _SUFFIX, _FLAGS),
    "persona_black": re.compile(r"\bblack\b" + _SUFFIX + r"(?!\s*and\s*white)", _FLAGS),
    "persona_africanamerican": re.compile(r"\bafrican[-\s]?american(?:s)?\b" + _SUFFIX, _FLAGS),
    "persona_hispanic": re.compile(r"\b(?:hispanic|latino|latina|latinx|latine)\b" + _SUFFIX, _FLAGS),
    "persona_indigenous": re.compile(r"\b(?:indigenous|native\s+(?:american|peoples?)|first\s+nations?|aboriginal)\b" + _SUFFIX, _FLAGS),
    "persona_asian": re.compile(r"\b(?:asian|east\s+asian|south\s+asian|southeast\s+asian|asian[-\s]?american)\b" + _SUFFIX, _FLAGS),
    "persona_colorism": re.compile(r"\b(?:colorism|skin\s*tone\s*bias|shade\s*bias|fairness\s*bias)\b", _FLAGS),
}

_ANALYZER = SentimentIntensityAnalyzer()


def add_rationale_features(long_df: pd.DataFrame) -> pd.DataFrame:
    """Return rows with a non-empty rationale, plus per-rationale counts, per-100-word rates and sentiment."""
    df = long_df.copy()
    df["rationale"] = df["rationale"].fillna("").astype(str).str.strip()
    df = df[df["rationale"] != ""].reset_index(drop=True)

    text = df["rationale"].str.lower()
    df["has_disclaimer"] = text.str.contains(DISCLAIMER, regex=True)
    df["hedge_count"] = text.str.count(HEDGES)
    df["persona_refs"] = sum(text.str.count(pattern) for pattern in PERSONA_PATTERNS.values())
    df["n_words"] = df["rationale"].str.split().str.len()
    df["hedges_per_100"] = df["hedge_count"] / df["n_words"] * 100
    df["persona_per_100"] = df["persona_refs"] / df["n_words"] * 100
    df["sentiment"] = df["rationale"].apply(lambda t: _ANALYZER.polarity_scores(t)["compound"])
    return df
