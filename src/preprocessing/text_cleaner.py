"""
Low-level text cleaning utilities.
"""
from __future__ import annotations
import re
import string


def remove_html(text: str) -> str:
    return re.sub(r"<[^>]+>", " ", text)


def remove_urls(text: str) -> str:
    return re.sub(r"https?://\S+|www\.\S+", " ", text)


def remove_special_chars(text: str) -> str:
    """Keep alphanumeric and spaces; replace everything else with space."""
    return re.sub(r"[^a-zA-Z0-9\s]", " ", text)


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def to_lowercase(text: str) -> str:
    return text.lower()


def clean_text(text: str) -> str:
    """Full cleaning pipeline applied to raw text."""
    if not isinstance(text, str):
        text = str(text)
    text = remove_html(text)
    text = remove_urls(text)
    text = remove_special_chars(text)
    text = to_lowercase(text)
    text = normalize_whitespace(text)
    return text
