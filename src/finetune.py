"""Fine-tuning and evaluation helpers for Exp 4 (works on CPU, Colab GPU or Kaggle GPU).

Design ("everything the same except the training data"):
- every condition starts from the same pretrained openai/whisper-tiny weights
- same number of optimisation steps, batch size, learning rate schedule and seed
- same fixed test sets (speaker-disjoint from all training data)
- same decoding as the baseline (language="pt", task="transcribe", greedy)
A plain PyTorch loop is used instead of the HF Trainer so the code does not depend on one
transformers version (Colab and local versions differ).
"""
from __future__ import annotations

import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_audio(path: Path, sr: int = 16_000) -> np.ndarray:
    import librosa
    import soundfile as sf
    audio, file_sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return librosa.resample(audio, orig_sr=file_sr, target_sr=sr) if file_sr != sr else audio


class AudioCache:
    """Loads each clip once and keeps it in memory (≈ 4k clips × 4 s ≈ 1 GB)."""

    def __init__(self, clips_dir: Path):
        self.clips_dir, self.cache = Path(clips_dir), {}

    def __call__(self, name: str) -> np.ndarray:
        if name not in self.cache:
            self.cache[name] = load_audio(self.clips_dir / name)
        return self.cache[name]


def make_batch(rows: pd.DataFrame, audio: AudioCache, processor, device, dtype):
    feats = processor.feature_extractor([audio(p) for p in rows["path"]], sampling_rate=16_000,
                                        return_tensors="pt").input_features.to(device, dtype)
    tok = processor.tokenizer(list(rows["sentence"]), padding=True, return_tensors="pt")
    labels = tok.input_ids.masked_fill(tok.attention_mask.eq(0), -100)
    # the model adds the decoder start token itself; drop it from the labels if the tokenizer added it
    start = processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    if (labels[:, 0] == start).all():
        labels = labels[:, 1:]
    return feats, labels.to(device)


def train(model, processor, train_df: pd.DataFrame, audio: AudioCache, *, steps: int, batch_size: int,
          lr: float, warmup: int, seed: int, device, dtype, log_every: int = 50) -> list[dict]:
    """Fine-tune for a fixed number of steps, sampling batches by cycling through shuffled epochs."""
    set_seed(seed)
    processor.tokenizer.set_prefix_tokens(language="portuguese", task="transcribe")
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    # linear warm-up, then linear decay to 0
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warmup) if s < warmup else max(0.0, (steps - s) / max(1, steps - warmup)))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    rng = np.random.default_rng(seed)
    order, pos, log, t0 = rng.permutation(len(train_df)), 0, [], time.time()
    for step in range(steps):
        if pos + batch_size > len(order):
            order, pos = rng.permutation(len(train_df)), 0
        idx = order[pos:pos + batch_size] if len(train_df) >= batch_size else rng.integers(0, len(train_df), batch_size)
        pos += batch_size
        feats, labels = make_batch(train_df.iloc[idx], audio, processor, device, torch.float32)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            loss = model(input_features=feats, labels=labels).loss
        opt.zero_grad(set_to_none=True)
        if use_amp:
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if step % log_every == 0 or step == steps - 1:
            lv = float(loss.detach())
            log.append({"step": step, "loss": lv, "lr": sched.get_last_lr()[0], "sec": time.time() - t0})
            print(f"  step {step:4d}/{steps}  loss {lv:.3f}  ({time.time() - t0:.0f}s)")
    model.eval()
    return log


@torch.no_grad()
def transcribe(model, processor, df: pd.DataFrame, audio: AudioCache, *, device, batch_size: int = 32) -> list[str]:
    model.eval()
    hyps = []
    for start in range(0, len(df), batch_size):
        rows = df.iloc[start:start + batch_size]
        feats = processor.feature_extractor([audio(p) for p in rows["path"]], sampling_rate=16_000,
                                            return_tensors="pt").input_features.to(device, next(model.parameters()).dtype)
        ids = model.generate(feats, language="pt", task="transcribe", num_beams=1, do_sample=False)
        hyps += [h.strip() for h in processor.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)]
    return hyps


def diverse_selection(pool: pd.DataFrame, n: int, seed: int, speaker_col: str = "client_id") -> pd.DataFrame:
    """Round-robin over speakers (random order inside each speaker): as many different speakers as possible."""
    shuffled = pool.sample(frac=1.0, random_state=seed)
    shuffled = shuffled.assign(_rank=shuffled.groupby(speaker_col).cumcount())
    return shuffled.sort_values(["_rank"], kind="stable").head(n).drop(columns="_rank")


def concentrated_selection(pool: pd.DataFrame, n: int, seed: int, speaker_col: str = "client_id") -> pd.DataFrame:
    """Whole speakers, most active first: what 'just take N clips' tends to give in Common Voice."""
    counts = pool[speaker_col].value_counts()
    shuffled = pool.sample(frac=1.0, random_state=seed)
    shuffled = shuffled.assign(_order=shuffled[speaker_col].map({s: i for i, s in enumerate(counts.index)}))
    return shuffled.sort_values("_order", kind="stable").head(n).drop(columns="_order")


def oversampled_selection(pool: pd.DataFrame, n: int, n_unique: int, seed: int) -> pd.DataFrame:
    """Random oversampling: n_unique random clips repeated until n rows (exact copies)."""
    base = pool.sample(n=n_unique, random_state=seed)
    reps = math.ceil(n / n_unique)
    return pd.concat([base] * reps).head(n)
