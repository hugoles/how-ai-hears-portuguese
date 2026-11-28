"""Build the evaluation set and fetch its audio from the Common Voice archive."""
from __future__ import annotations

import tarfile
from pathlib import Path

import pandas as pd


def cap_per_speaker(df: pd.DataFrame, cap: int, seed: int, speaker_col: str = "client_id") -> pd.DataFrame:
    """Keep at most `cap` randomly chosen clips per speaker (reproducible with `seed`).

    Why: in Common Voice 27.0 Portuguese one speaker recorded 26% of the pt-BR clips.
    Without a cap, the evaluation would mostly measure that one person (see the audit).
    """
    shuffled = df.sample(frac=1.0, random_state=seed)        # reproducible random order
    return shuffled.groupby(speaker_col, sort=False).head(cap).reset_index(drop=True)


def extract_clips(archive: str | Path, wanted: set[str], clips_dir: str | Path) -> int:
    """Stream through the .tar.gz once and extract only the mp3 files in `wanted`.

    Reads the whole archive (≈4.85 GB) but writes only the requested clips.
    Returns how many files were written.
    """
    clips_dir = Path(clips_dir)
    clips_dir.mkdir(parents=True, exist_ok=True)
    remaining = set(wanted)
    written = 0
    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            name = Path(member.name).name
            if member.isfile() and name in remaining:
                f = tar.extractfile(member)
                (clips_dir / name).write_bytes(f.read())
                remaining.discard(name)
                written += 1
                if not remaining:
                    break
    if remaining:
        print(f"WARNING: {len(remaining)} clips were not found in the archive")
    return written
