"""Shared text normalization for training and the Streamlit app."""

import re


URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)


def combine_text(title: str = "", tags: str = "", description: str = "") -> str:
    parts = [title or "", tags or "", description or ""]
    text = " ".join(str(part).replace("No Tags", "") for part in parts)
    return URL_RE.sub(" ", text).lower()
