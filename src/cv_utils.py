"""Helpers for loading Common Voice metadata (TSV files).

Common Voice TSVs contain free text (sentences, accents) with quotes and other
characters that break default CSV parsing, so everything is read as raw strings.
"""
from __future__ import annotations

import csv
import re
import unicodedata
from pathlib import Path

import pandas as pd

PT_PT = "pt-PT"
PT_BR = "pt-BR"
UNLABELLED = "unlabelled"
OTHER = "other"


def load_tsv(path: str | Path) -> pd.DataFrame:
    """Read a Common Voice TSV as strings. Empty cells stay as '' (not NaN)."""
    return pd.read_csv(
        path,
        sep="\t",
        quoting=csv.QUOTE_NONE,
        dtype=str,
        keep_default_na=False,
        na_values=[],
        encoding="utf-8",
        on_bad_lines="warn",
    )


def strip_accents(text: str) -> str:
    """'Português de Portugal' -> 'portugues de portugal' (lowercase, no diacritics)."""
    text = unicodedata.normalize("NFKD", str(text).lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def normalize_variant(value: str) -> str:
    """Map the raw `variant` column to pt-PT / pt-BR / other / unlabelled.

    Terminology: pt-PT and pt-BR are national *varieties* of Portuguese (they differ in
    pronunciation, vocabulary, grammar and spelling). Common Voice names the column
    `variant`, so the code keeps that name; the report says "variety". Regional
    *accents* inside a variety live in the separate `accents` column (see accents_map.py).

    The exact strings in the release are not documented, so keywords are matched.
    'brasil' is checked first because 'Português Brasileiro' also contains
    'portugu'. Unknown non-empty values become 'other'; inspect them in the audit.
    """
    v = strip_accents(value).strip()
    if not v:
        return UNLABELLED
    if any(k in v for k in ("brasil", "brazil", "pt-br", "pt_br")):
        return PT_BR
    if any(k in v for k in ("portugal", "europeu", "european", "pt-pt", "pt_pt")):
        return PT_PT
    return OTHER


def normalize_sentence(text: str) -> str:
    """Light normalization used only to detect identical sentences across variants."""
    text = unicodedata.normalize("NFC", str(text).lower())
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def split_multi(value: str) -> list[str]:
    """Common Voice stores several accents in one cell separated by '|'."""
    return [p.strip() for p in str(value).split("|") if p.strip()]
