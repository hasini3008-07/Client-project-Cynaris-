"""
Full NLP preprocessing pipeline:
  clean → tokenize → remove stopwords → lemmatize
Combines product_title + description into a single text feature.
"""
from __future__ import annotations
import os
import pandas as pd

import nltk

# Download required NLTK data (silent if already present)
def _ensure_nltk():
    for resource in [
        ("tokenizers/punkt",          "punkt"),
        ("tokenizers/punkt_tab",      "punkt_tab"),
        ("corpora/stopwords",         "stopwords"),
        ("corpora/wordnet",           "wordnet"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
    ]:
        path, name = resource
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)

_ensure_nltk()

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from config.settings import (
    COL_TITLE, COL_DESCRIPTION,
    COL_COMBINED_TEXT, COL_CLEANED_TEXT,
)
from src.preprocessing.text_cleaner import clean_text
from src.utils.logger import get_logger

logger = get_logger(__name__)

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


def combine_title_description(df: pd.DataFrame) -> pd.DataFrame:
    """
    Concatenate product_title and description with a space.
    Title is prepended so its tokens have natural repetition weight.
    """
    df = df.copy()
    df[COL_COMBINED_TEXT] = (
        df[COL_TITLE].astype(str) + " " + df[COL_DESCRIPTION].astype(str)
    )
    return df


def preprocess_text(text: str) -> str:
    """
    Full preprocessing pipeline for a single string:
    1. clean (HTML, URLs, special chars, lowercase)
    2. tokenize
    3. remove stopwords
    4. lemmatize
    """
    cleaned = clean_text(text)
    tokens = word_tokenize(cleaned)
    tokens = [t for t in tokens if t.isalpha() and t not in STOP_WORDS]
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]
    return " ".join(tokens)


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply combine → preprocess to the whole DataFrame.
    Adds COL_COMBINED_TEXT and COL_CLEANED_TEXT columns.
    """
    logger.info("Combining title + description …")
    df = combine_title_description(df)

    logger.info("Preprocessing %d texts (tokenize / stopwords / lemmatize) …", len(df))
    df[COL_CLEANED_TEXT] = df[COL_COMBINED_TEXT].apply(preprocess_text)

    empty = (df[COL_CLEANED_TEXT].str.strip() == "").sum()
    if empty > 0:
        logger.warning("%d rows produced empty cleaned text", empty)

    logger.info("Preprocessing complete.")
    return df
