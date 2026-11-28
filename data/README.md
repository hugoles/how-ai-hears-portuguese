# Data

**Dataset:** Mozilla Common Voice Scripted Speech 27.0, Portuguese (Mozilla Data Collective). License: CC0.
Cite: Ardila et al. (2020), *Common Voice: A Massively-Multilingual Speech Corpus*, LREC, plus the dataset version and URL.

Columns used: `variant` = national **variety** (pt-PT / pt-BR); `accents` = self-reported regional **accent** (free text, often empty).

The audio is **not** committed to this repository (too large). To reproduce:

1. Create an account on Mozilla Data Collective, accept the terms and download the Portuguese release 27.0.
2. Extract it. You get a folder like `cv-corpus-27.0-XXXX-XX-XX/pt/` containing `validated.tsv`,
   `train.tsv`, `dev.tsv`, `test.tsv`, `clip_durations.tsv` and `clips/`.
   For the audit only the TSV files are needed:
   `tar -xzf <file>.tar.gz --include "*.tsv" --include "*README.md" --exclude "*/clips/*"`
3. Either move that `pt/` folder to `data/raw/pt/`, **or** set an environment variable pointing to it:
   - PowerShell: `$env:CV_DATA_DIR = "D:\path\to\cv-corpus-27.0-XXXX\pt"`
   - Colab: `os.environ["CV_DATA_DIR"] = "/content/drive/MyDrive/cv/pt"` (before the setup cell)

**Dataset terms (from the datasheet):** it is **forbidden to re-host or re-share** the dataset and
**forbidden to try to identify speakers**. So this repository never includes audio, TSV files or
per-clip metadata. It only includes code that regenerates them from your own download.

**Datasheet facts (release cv-corpus-27.0-2026-09-11, file `common-voice-scripted-speech-27-0-portug-c1c03212.tar.gz`, 4.85 GB):**
198,059 clips, 230.38 h (188.84 h validated), 3,860 speakers; 162,350 validated clips.
Variety labels: pt-BR 86,209 clips / 624 speakers; pt-PT 3,428 clips / **76 speakers**.
That leaves ~55% of clips with no variety label. Gender declared by only 20.4% of speakers, age by 22.1%.

## Folders
- `raw/`: original download (git-ignored)
- `processed/`: files the notebooks create (git-ignored, because per-clip metadata counts as re-sharing). Re-run notebook 01 to regenerate them.
