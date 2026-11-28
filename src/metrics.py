"""Error metrics used by every experiment notebook.

Definitions (state them in the report):
- Utterance error counts come from jiwer's alignment: S (substitutions), D (deletions),
  I (insertions), H (hits). N = number of reference words = S + D + H.
- **Corpus WER** of a group = sum(S + D + I) / sum(N) over its utterances (the standard definition).
  Long sentences weigh more.
- **Speaker-averaged WER** = mean over speakers of each speaker's corpus WER. Every speaker
  counts the same, however many clips they recorded.
- Confidence intervals: **bootstrap over speakers** (resample speakers, keep all their clips),
  because clips of the same speaker are not independent.
"""
from __future__ import annotations

import jiwer
import numpy as np
import pandas as pd

from normalize import normalize_text


def utterance_scores(df: pd.DataFrame, ref_col: str = "sentence", hyp_col: str = "hypothesis") -> pd.DataFrame:
    """Add normalized ref/hyp and per-utterance word and character error counts."""
    out = df.copy()
    out["ref"] = out[ref_col].fillna("").map(normalize_text)
    out["hyp"] = out[hyp_col].fillna("").map(normalize_text)
    S, D, I, H, cerr, cn = [], [], [], [], [], []
    for r, h in zip(out["ref"], out["hyp"]):
        w = jiwer.process_words(r, h)
        S.append(w.substitutions); D.append(w.deletions); I.append(w.insertions); H.append(w.hits)
        c = jiwer.process_characters(r, h)
        cerr.append(c.substitutions + c.deletions + c.insertions)
        cn.append(c.substitutions + c.deletions + c.hits)
    out["S"], out["D"], out["I"], out["H"] = S, D, I, H
    out["n_ref"] = out["S"] + out["D"] + out["H"]
    out["errors"] = out["S"] + out["D"] + out["I"]
    out["wer"] = out["errors"] / out["n_ref"].clip(lower=1)
    out["char_errors"], out["n_chars"] = cerr, cn
    return out


def corpus_wer(g: pd.DataFrame) -> float:
    return g["errors"].sum() / g["n_ref"].sum()


def corpus_cer(g: pd.DataFrame) -> float:
    return g["char_errors"].sum() / g["n_chars"].sum()


def speaker_table(g: pd.DataFrame, speaker_col: str = "client_id") -> pd.DataFrame:
    """One row per speaker: summed errors/words and the speaker's own corpus WER."""
    t = g.groupby(speaker_col).agg(errors=("errors", "sum"), n_ref=("n_ref", "sum"), clips=("errors", "size"))
    t["wer"] = t["errors"] / t["n_ref"]
    return t


def bootstrap_speakers(spk: pd.DataFrame, B: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Resample speakers with replacement B times.

    Returns arrays of length B with the corpus WER and the speaker-averaged WER of each resample.
    """
    e, n, w = spk["errors"].to_numpy(), spk["n_ref"].to_numpy(), spk["wer"].to_numpy()
    idx = rng.integers(0, len(spk), size=(B, len(spk)))
    return {"corpus": e[idx].sum(1) / n[idx].sum(1), "speaker_avg": w[idx].mean(1)}


def ci(a: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    lo, hi = np.percentile(a, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)
