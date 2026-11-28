# How AI Hears Portuguese in Portugal and Brazil

**Measuring, locating and reducing a speech-recognition gap caused by imbalanced data**

Individual project for *Artificial Intelligence and Society* (Master in Artificial Intelligence, University of Porto, 2026/2027).
Author: **Hugo Coutinho de Castro Dutra**.

---

## Why this project

Speech-recognition systems usually report one score for "Portuguese". Portuguese is an official language in
nine countries, and its two main standards, **European (pt-PT)** and **Brazilian (pt-BR)**, are pronounced
differently (the African and Asian varieties generally follow the European written norm). This project compares
pt-PT and pt-BR, the only varieties labelled in the data. Open speech data comes mostly from Brazil. In Mozilla Common Voice 27.0, the corpus used here, validated pt-BR
speech outnumbers pt-PT **38 to 1 in clips (35 to 1 in hours)**.

This project asks what that imbalance does to an open model, OpenAI's **Whisper**, and whether the problem
can be fixed. It combines four topics of the course: **imbalanced data**, **bias and fairness**,
**data-centric AI** and **missing data**.

| | Question | Short answer |
|---|---|---|
| **RQ1** | Is there a gap between the varieties, and does the overall score hide it? | **Yes.** WER 70.4% (pt-PT) vs 59.6% (pt-BR), 23 points on *identical sentences*. The dataset-weighted "Portuguese" score (59.8%) hides it completely. |
| **RQ2** | Are under-represented regional accents served worse, in both countries? | **In Brazil, yes** (1.6× between regions). **In Portugal it cannot be measured**: only Lisbon has enough data, and missing labels are *not* missing at random. |
| **RQ3** | Where and why do errors accumulate: which words, which sounds? | **Substitutions in short function words** (*ele* 82% wrong in pt-PT vs 23% in pt-BR), consistent with European **vowel reduction**. The model does not "Brazilianize" spelling; the reading prompts do. |
| **RQ4** | Can more or better data close the gap? | **More pt-PT data, yes:** all 1,606 clips cut pt-PT error by 11 points and nearly close the gap. **Majority (pt-BR) data widens it**; oversampling makes things worse. The corpus runs out of pt-PT data before the fix is complete. |

<p align="center">
  <img src="figures/fig1_reweighting_curve.png" width="48%" alt="Overall WER depends on the weight given to pt-PT">
  <img src="figures/fig6_exp4_data_conditions.png" width="48%" alt="Effect of each training condition">
</p>
<p align="center">
  <img src="figures/fig5_exp4_learning_curve.png" width="90%" alt="Learning curve with more pt-PT data">
</p>

---

## Repository structure

```
├── notebooks/         # the full pipeline, run in order (01 → 06c); outputs are kept
├── src/               # reusable code: data loading, accent→region mapping, normalization, metrics, fine-tuning
├── results/           # every table produced by the notebooks (aggregate CSVs only)
├── figures/           # every figure produced by the notebooks
├── data/README.md     # how to download Common Voice 27.0 (the data itself is not in this repo)
└── requirements.txt
```

| Notebook | What it does | Hardware | Time |
|---|---|---|---|
| [`01_data_audit`](notebooks/01_data_audit.ipynb) | Data profiling before any modelling: imbalance, speaker concentration, regional coverage, missing labels, sentence overlap, spelling markers | CPU | < 1 min |
| [`02_inference_baseline`](notebooks/02_inference_baseline.ipynb) | Evaluation set (≤ 50 clips per speaker), extracts only those clips, transcribes 6,803 clips with Whisper tiny. Resumable | CPU | ~30 min |
| [`03_exp1_gap_aggregation`](notebooks/03_exp1_gap_aggregation.ipynb) | **RQ1**: WER per variety with speaker-bootstrap CIs, tests, four aggregation schemes, cap sensitivity, matched sentences, controlled regression | CPU | ~1 min |
| [`04_exp2_subgroups`](notebooks/04_exp2_subgroups.ipynb) | **RQ2**: WER per region, gender, age; per-speaker spread; coverage vs error; do speakers with missing labels differ? | CPU | ~1 min |
| [`05_exp3_error_analysis`](notebooks/05_exp3_error_analysis.ipynb) | **RQ3**: error types, hallucinations, word classes, per-word gaps and confusions, Brazilianization probes | CPU | ~1 min |
| [`06a_exp4_prepare_data`](notebooks/06a_exp4_prepare_data.ipynb) | **RQ4** prep: speaker-disjoint splits, training sets per condition, a bundle for Colab | CPU | ~5 min |
| [`06b_exp4_finetune`](notebooks/06b_exp4_finetune.ipynb) | **RQ4**: fine-tunes Whisper tiny under 10 data conditions (20 runs; only the data changes). Resumable | **GPU** (free Colab T4) | ~2 h |
| [`06c_exp4_analysis`](notebooks/06c_exp4_analysis.ipynb) | **RQ4** analysis: corpus vs robust (capped) WER, paired bootstrap CIs, learning curve, same-budget comparisons, leakage check | CPU | < 1 min |

---

## Reproduce

1. **Get the data** (free account, accept the terms): see [`data/README.md`](data/README.md).
2. **Install** (Python 3.12):
   ```bash
   uv venv .venv --python 3.12
   uv pip install --python .venv -r requirements.txt
   ```
   or `pip install -r requirements.txt`.
3. **Run the notebooks in order.** `02` can run in chunks (`MAX_MINUTES=8`) or as a quick test (`SMOKE_N=200`).
4. **Fine-tuning on Colab** (`06b`): upload `data/processed/finetune_bundle.zip` (made by `06a`) to
   `MyDrive/AIS_project/`, open `06b` in Colab with a T4 GPU and *Run all*. Finished runs are skipped if Colab
   disconnects. Download `MyDrive/AIS_project/exp4_results/` into `data/processed/exp4_results/` and run `06c`.

The model is the open-source [`openai/whisper-tiny`](https://huggingface.co/openai/whisper-tiny) (MIT licence),
run locally through Hugging Face `transformers`. No paid API is used.

## Main methodological choices

- **Per-speaker cap (≤ 50 clips):** one pt-BR speaker recorded 26% of all pt-BR clips; without a cap the
  evaluation would mostly measure a handful of people.
- **Speaker bootstrap** for every confidence interval: clips of the same speaker are not independent.
- **Same sentences, both varieties:** 82.7% of pt-PT clips use prompts also read in pt-BR, so the gap is
  tested on identical text.
- **Corpus WER and capped WER:** Whisper sometimes loops and writes far more words than were spoken; capped
  WER (each utterance ≤ 100%) keeps one runaway output from dominating a comparison.
- **"Everything equal except the data"** in fine-tuning: same weights, steps, learning rate and decoding; a
  **pt-BR control** of the same size separates the effect of the variety from generic fine-tuning; 3 seeds for
  the core conditions.

## Data, privacy and ethics

The Common Voice terms forbid **re-sharing the dataset** and **attempting to identify speakers**. This
repository therefore contains **no audio, no TSV files, no speaker IDs and no per-clip outputs**: only code,
aggregate result tables and figures. Free-text accent labels written by fewer than three speakers are not
displayed or saved, because some of them are personal descriptions.

## References (main)

- Radford et al. (2023). *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper). ICML.
- Ardila et al. (2020). *Common Voice: A Massively-Multilingual Speech Corpus*. LREC.
- Koenecke et al. (2020). *Racial disparities in automated speech recognition*. PNAS.
- Carvalho et al. (2025). *CAMÕES: A Comprehensive ASR Benchmark for European Portuguese*. arXiv:2508.19721.
- Gebru et al. (2021). *Datasheets for Datasets*. CACM.
