"""
03_full_pipeline.py
Hey Pakize – Tam Pipeline (Adım 1-4)
BM 480 Derin Öğrenme Projesi
Grup: Barış Aslan, Pınar Ünver, Beytullah Tütüncü, Tuğçe Deniz

Adım 1 : Raw WAV → Aggressive VAD (top_db=20) → augmented/clean_{pos,neg}/
Adım 2 : Temiz ses → 6 In-memory Augmentation varyantı (+ original = 7 toplam)
Adım 3 : Augmented sesler → 39-feature MFCC+Delta+Delta-Delta (87 frame, 2s)
           → Flatten (3393 features) → features/features_mfcc39.csv
           → reports/pipeline_report.txt
Adım 4 : t-SNE 2B scatter plot → reports/tsne_plot.png

Parallelism  : concurrent.futures.ProcessPoolExecutor (per-file extraction)
Key spec     : NO time-averaging; temporal structure fully preserved.
"""

from __future__ import annotations

import concurrent.futures
import csv
import json
import logging
import multiprocessing
import os
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

# ─── Reproducibility ──────────────────────────────────────────────────────────
RANDOM_SEED: int = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# ─── Audio Config ─────────────────────────────────────────────────────────────
SAMPLE_RATE: int = 16_000             # 16 kHz — optimal for speech / wake-word
TARGET_DURATION: float = 2.0          # seconds  →  fixed window
TARGET_SAMPLES: int = int(SAMPLE_RATE * TARGET_DURATION)  # 32 000 samples

VAD_TOP_DB: int = 20                  # aggressive VAD threshold (dB)

# ─── Feature Config ───────────────────────────────────────────────────────────
N_MFCC: int = 13                      # base MFCCs
N_FEATURES_PER_FRAME: int = 39       # 13 MFCC + 13 Δ + 13 ΔΔ
MAX_PAD_LEN: int = 87                # time frames at 16kHz/2s (hop_length=512 default)
N_FEATURES_FLAT: int = N_FEATURES_PER_FRAME * MAX_PAD_LEN  # 3 393

# ─── Augmentation tags ────────────────────────────────────────────────────────
AUG_TAGS: list[str] = [
    "original",
    "white_noise_2pct",
    "white_noise_5pct",
    "pitch_up2",
    "pitch_down2",
    "time_stretch_slow",
    "time_stretch_fast",
]

# ─── Directories ──────────────────────────────────────────────────────────────
BASE: Path = Path(__file__).resolve().parent.parent   # hey_pakize/

RAW_POS: Path = BASE / "data" / "positive"
RAW_NEG: Path = BASE / "data" / "negative"

CLEAN_POS: Path = BASE / "augmented" / "clean_positive"
CLEAN_NEG: Path = BASE / "augmented" / "clean_negative"

AUG_POS: Path = BASE / "augmented" / "positive"
AUG_NEG: Path = BASE / "augmented" / "negative"

FEATURES_CSV: Path = BASE / "features" / "features_mfcc39.csv"
REPORT_TXT: Path = BASE / "reports" / "pipeline_report.txt"
TSNE_PLOT: Path = BASE / "reports" / "tsne_plot.png"

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("hey_pakize")


# ─── Data container ───────────────────────────────────────────────────────────

@dataclass
class ExtractionResult:
    """Holds the outcome of a single file's feature extraction."""
    filename: str
    augmentation_type: str
    features: Optional[np.ndarray]
    label: int
    error: Optional[str] = None

    @property
    def success(self) -> bool:
        return self.features is not None


# ══════════════════════════════════════════════════════════════════════════════
# Audio helpers
# ══════════════════════════════════════════════════════════════════════════════

def pad_or_crop(y: np.ndarray, n: int = TARGET_SAMPLES) -> np.ndarray:
    """Fix audio length to exactly *n* samples (right-zero-pad or head-crop)."""
    if len(y) >= n:
        return y[:n]
    return np.pad(y, (0, n - len(y)), mode="constant")


def vad_trim(y: np.ndarray) -> np.ndarray:
    """
    Aggressive energy-based VAD.
    Removes leading/trailing silence below (peak - top_db) dB.
    Returns trimmed signal without altering amplitude.
    """
    trimmed, _ = librosa.effects.trim(y, top_db=VAD_TOP_DB)
    return trimmed


# ══════════════════════════════════════════════════════════════════════════════
# Augmentation
# ══════════════════════════════════════════════════════════════════════════════

def augment_in_memory(y: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """
    Generate 7 variants (including original) from a single clean signal.
    All variants are VAD-trimmed and then padded/cropped to TARGET_SAMPLES.

    Augmentation strategies:
      - White noise: additive Gaussian noise at 2% and 5% of RMS amplitude
      - Pitch shift : ±2 semitones (resampling-based, preserves duration)
      - Time stretch: rate 0.9 (slow) and 1.1 (fast)
    """
    rng = np.random.default_rng(RANDOM_SEED)
    amp: float = float(np.sqrt(np.mean(y ** 2))) or 1e-6   # RMS amplitude

    def _prep(sig: np.ndarray) -> np.ndarray:
        return pad_or_crop(vad_trim(sig))

    variants: list[tuple[str, np.ndarray]] = [
        ("original",          _prep(y.copy())),
        ("white_noise_2pct",  _prep(y + rng.standard_normal(len(y)).astype(np.float32) * 0.02 * amp)),
        ("white_noise_5pct",  _prep(y + rng.standard_normal(len(y)).astype(np.float32) * 0.05 * amp)),
        ("pitch_up2",         _prep(librosa.effects.pitch_shift(y, sr=SAMPLE_RATE, n_steps=2))),
        ("pitch_down2",       _prep(librosa.effects.pitch_shift(y, sr=SAMPLE_RATE, n_steps=-2))),
        ("time_stretch_slow", _prep(librosa.effects.time_stretch(y, rate=0.9))),
        ("time_stretch_fast", _prep(librosa.effects.time_stretch(y, rate=1.1))),
    ]
    return variants


# ══════════════════════════════════════════════════════════════════════════════
# Feature extraction  (runs inside worker processes)
# ══════════════════════════════════════════════════════════════════════════════

def _extract_39_features(y: np.ndarray) -> np.ndarray:
    """
    Core feature extraction — NO time-axis averaging.

    Computes:
      • 13 MFCCs          →  (13, T)
      • 13 Delta  (Δ)     →  (13, T)
      • 13 Delta-Delta(ΔΔ)→  (13, T)
    Stacks →  (39, T)
    Pads/truncates T axis to MAX_PAD_LEN (87 frames)
    Flattens → (3393,)

    Returns
    -------
    np.ndarray  shape (N_FEATURES_FLAT,) = (3393,)
    """
    mfcc: np.ndarray = librosa.feature.mfcc(y=y, sr=SAMPLE_RATE, n_mfcc=N_MFCC)  # (13, T)
    delta: np.ndarray = librosa.feature.delta(mfcc, order=1)                       # (13, T)
    delta2: np.ndarray = librosa.feature.delta(mfcc, order=2)                      # (13, T)

    # Stack along feature axis  →  (39, T)
    combined: np.ndarray = np.vstack([mfcc, delta, delta2])

    # Align temporal axis
    n_frames: int = combined.shape[1]
    if n_frames < MAX_PAD_LEN:
        pad_w: int = MAX_PAD_LEN - n_frames
        combined = np.pad(combined, ((0, 0), (0, pad_w)), mode="constant")
    else:
        combined = combined[:, :MAX_PAD_LEN]

    return combined.flatten().astype(np.float32)   # (3393,)


def _worker_extract(args: tuple[Path, str, int]) -> ExtractionResult:
    """
    Worker function executed in a subprocess.
    args = (wav_path, augmentation_tag, label)

    The function:
      1. Loads raw WAV
      2. Applies VAD + pad/crop
      3. Runs augmentation for the specific tag
      4. Extracts 39-feature MFCC matrix and flattens
    """
    wav_path, aug_tag, label = args
    try:
        y, _ = librosa.load(str(wav_path), sr=SAMPLE_RATE, mono=True)
        y_clean = vad_trim(y)

        if len(y_clean) < SAMPLE_RATE * 0.1:
            return ExtractionResult(
                filename=wav_path.name,
                augmentation_type=aug_tag,
                features=None,
                label=label,
                error="too_short_after_vad",
            )

        # Generate all 7 variants, pick the one matching aug_tag
        variants = augment_in_memory(y_clean)
        variant_map = dict(variants)

        if aug_tag not in variant_map:
            return ExtractionResult(
                filename=wav_path.name,
                augmentation_type=aug_tag,
                features=None,
                label=label,
                error=f"unknown_aug_tag:{aug_tag}",
            )

        y_aug = variant_map[aug_tag]
        features = _extract_39_features(y_aug)

        return ExtractionResult(
            filename=wav_path.name,
            augmentation_type=aug_tag,
            features=features,
            label=label,
        )

    except Exception as exc:   # noqa: BLE001
        return ExtractionResult(
            filename=wav_path.name,
            augmentation_type=aug_tag,
            features=None,
            label=label,
            error=str(exc),
        )


# ══════════════════════════════════════════════════════════════════════════════
# Step 1 – VAD Cleaning (save clean files for inspection)
# ══════════════════════════════════════════════════════════════════════════════

def step1_vad(raw_dir: Path, clean_dir: Path, label_name: str) -> int:
    """Load raw WAVs → VAD trim → save to clean_dir."""
    clean_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(raw_dir.glob("*.wav"))

    if not files:
        log.warning("[VAD] %s içinde .wav bulunamadı → atlandı.", raw_dir)
        return 0

    saved = 0
    for fpath in tqdm(files, desc=f"VAD [{label_name}]", unit="file"):
        try:
            y, _ = librosa.load(str(fpath), sr=SAMPLE_RATE, mono=True)
            y_clean = vad_trim(y)

            if len(y_clean) < SAMPLE_RATE * 0.1:
                log.warning("  ↳ çok kısa, atlandı: %s", fpath.name)
                continue

            out_path = clean_dir / fpath.name
            sf.write(str(out_path), y_clean, SAMPLE_RATE)
            saved += 1
        except Exception as exc:   # noqa: BLE001
            log.warning("  ↳ bozuk dosya: %s – %s", fpath.name, exc)

    log.info("[VAD] %s → %d/%d dosya temizlendi → %s", label_name, saved, len(files), clean_dir)
    return saved


# ══════════════════════════════════════════════════════════════════════════════
# Step 2 – Augmented file cache (optional: write to disk for inspection)
# ══════════════════════════════════════════════════════════════════════════════

def step2_write_augmented(clean_dir: Path, aug_dir: Path, label_name: str) -> int:
    """
    Write augmented variants to disk (aug_dir) for reproducibility/debugging.
    The main extraction step (step 3) re-generates them in-memory for speed.
    """
    aug_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(clean_dir.glob("*.wav"))

    if not files:
        log.warning("[AUG] %s içinde .wav bulunamadı → atlandı.", clean_dir)
        return 0

    saved = 0
    for fpath in tqdm(files, desc=f"Aug [{label_name}]", unit="file"):
        try:
            y, _ = librosa.load(str(fpath), sr=SAMPLE_RATE, mono=True)
            for aug_tag, y_aug in augment_in_memory(y):
                out_name = f"{fpath.stem}_{aug_tag}.wav"
                sf.write(str(aug_dir / out_name), y_aug, SAMPLE_RATE)
                saved += 1
        except Exception as exc:   # noqa: BLE001
            log.warning("  ↳ augmentation başarısız: %s – %s", fpath.name, exc)

    log.info("[AUG] %s → %d augmented dosya → %s", label_name, saved, aug_dir)
    return saved


# ══════════════════════════════════════════════════════════════════════════════
# Step 3 – Parallel 39-feature extraction → CSV
# ══════════════════════════════════════════════════════════════════════════════

def step3_parallel_extract() -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """
    Use ProcessPoolExecutor to extract 39-feature MFCC vectors in parallel.

    Each raw clean WAV × 7 augmentation variants = 7 tasks per file.
    All tasks are dispatched concurrently across CPU cores.

    Returns
    -------
    X : np.ndarray  shape (N, 3393)
    y : np.ndarray  shape (N,)
    meta_rows : list[dict]  for CSV writing
    """
    FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)

    # Build full task list: (wav_path, aug_tag, label)
    tasks: list[tuple[Path, str, int]] = []
    for clean_dir, label in [(CLEAN_POS, 1), (CLEAN_NEG, 0)]:
        for wav_path in sorted(clean_dir.glob("*.wav")):
            for aug_tag in AUG_TAGS:
                tasks.append((wav_path, aug_tag, label))

    if not tasks:
        log.error("[EXTRACT] Hiç görev oluşturulamadı. clean_positive/negative dizinleri boş mu?")
        return np.empty((0, N_FEATURES_FLAT)), np.empty(0), []

    n_workers = max(1, multiprocessing.cpu_count() - 1)
    log.info("[EXTRACT] %d görev, %d worker ile işleniyor…", len(tasks), n_workers)

    results: list[ExtractionResult] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(_worker_extract, t): t for t in tasks}
        with tqdm(total=len(futures), desc="Feature Extraction", unit="clip") as pbar:
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                results.append(result)
                pbar.update(1)

    # ── Collect successes ──────────────────────────────────────────────────
    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    meta_rows: list[dict] = []
    skipped = 0

    for res in results:
        if not res.success:
            skipped += 1
            log.debug("  ↳ atlandı: %s [%s] – %s", res.filename, res.augmentation_type, res.error)
            continue

        row: dict = {
            "filename": res.filename,
            "augmentation_type": res.augmentation_type,
        }
        for i, v in enumerate(res.features, start=1):   # type: ignore[arg-type]
            row[f"feature_{i}"] = round(float(v), 6)
        row["label"] = res.label

        meta_rows.append(row)
        X_list.append(res.features)
        y_list.append(res.label)

    log.info("[EXTRACT] %d başarılı, %d atlandı (toplam %d görev)",
             len(X_list), skipped, len(tasks))

    # ── Write CSV ──────────────────────────────────────────────────────────
    fieldnames = (
        ["filename", "augmentation_type"]
        + [f"feature_{i}" for i in range(1, N_FEATURES_FLAT + 1)]
        + ["label"]
    )

    with FEATURES_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(meta_rows)

    log.info("[CSV] Kaydedildi → %s  (%d satır × %d sütun)",
             FEATURES_CSV, len(meta_rows), len(fieldnames))

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)
    return X, y, meta_rows


# ══════════════════════════════════════════════════════════════════════════════
# Step 4 – t-SNE visualization
# ══════════════════════════════════════════════════════════════════════════════

def step4_tsne(X: np.ndarray, y: np.ndarray) -> None:
    """Standardize → t-SNE 2D → dark-theme scatter plot."""
    if len(X) < 10:
        log.warning("[t-SNE] Yeterli örnek yok (%d), atlandı.", len(X))
        return

    TSNE_PLOT.parent.mkdir(parents=True, exist_ok=True)
    log.info("[t-SNE] StandardScaler + t-SNE hesaplanıyor …")

    X_scaled = StandardScaler().fit_transform(X)
    perplexity = min(30, max(5, len(X) // 4))

    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=RANDOM_SEED,
        max_iter=1000,
        init="pca",
        learning_rate="auto",
    )
    X_2d = tsne.fit_transform(X_scaled)           # (N, 2)

    # ── Dark-theme plot ────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    palette = {1: ("#00e676", "Hey Pakize (İzleme Kelimesi)"),
               0: ("#ff5252", "Negatif (Arka Plan)")}

    for lbl, (color, name) in palette.items():
        mask = y == lbl
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   c=color, label=name, alpha=0.65, s=14, linewidths=0)

    ax.set_title("t-SNE  –  Hey Pakize  |  39-Feature MFCC+Δ+ΔΔ Feature Space",
                 color="white", fontsize=14, pad=14)
    ax.set_xlabel("t-SNE Dim 1", color="#aaaaaa", fontsize=10)
    ax.set_ylabel("t-SNE Dim 2", color="#aaaaaa", fontsize=10)
    ax.tick_params(colors="#555555")
    for spine in ax.spines.values():
        spine.set_edgecolor("#2a2a3e")

    ax.legend(framealpha=0.2, facecolor="#1e1e2e", edgecolor="#444",
              labelcolor="white", fontsize=11)

    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    ax.text(0.5, -0.06,
            f"N={len(y)}  |  Pozitif={n_pos}  |  Negatif={n_neg}  |  "
            f"Features={N_FEATURES_FLAT}  |  SR={SAMPLE_RATE}Hz  |  Perplexity={perplexity}",
            transform=ax.transAxes, ha="center", color="#666666", fontsize=8)

    plt.tight_layout()
    plt.savefig(str(TSNE_PLOT), dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    log.info("[t-SNE] Kaydedildi → %s", TSNE_PLOT)


# ══════════════════════════════════════════════════════════════════════════════
# Step 5 – Text report
# ══════════════════════════════════════════════════════════════════════════════

def step5_report(
    y: np.ndarray,
    meta_rows: list[dict],
    elapsed_seconds: float,
) -> None:
    """Write a human-readable pipeline report to REPORT_TXT."""
    REPORT_TXT.parent.mkdir(parents=True, exist_ok=True)

    aug_counter: Counter = Counter(r["augmentation_type"] for r in meta_rows)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    ratio = round(n_neg / n_pos, 2) if n_pos > 0 else float("inf")
    raw_pos = len(list(RAW_POS.glob("*.wav")))
    raw_neg = len(list(RAW_NEG.glob("*.wav")))

    lines: list[str] = [
        "=" * 66,
        "  HEY PAKİZE – PIPELINE REPORT",
        f"  Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 66,
        "",
        "── AUDIO CONFIG ─────────────────────────────────────────────────",
        f"  Sample rate      : {SAMPLE_RATE} Hz",
        f"  Target duration  : {TARGET_DURATION} s  ({TARGET_SAMPLES} samples)",
        f"  VAD threshold    : {VAD_TOP_DB} dB  (aggressive)",
        "",
        "── FEATURE CONFIG ───────────────────────────────────────────────",
        f"  MFCC bands       : {N_MFCC}",
        f"  Feature channels : {N_FEATURES_PER_FRAME}  (13 MFCC + 13 Δ + 13 ΔΔ)",
        f"  Time frames      : {MAX_PAD_LEN}  (pad/truncate)",
        f"  Feature vector   : {N_FEATURES_FLAT}  (flattened, 1D per sample)",
        f"  Time averaged    : NO  ← temporal structure preserved",
        "",
        "── RAW DATA ─────────────────────────────────────────────────────",
        f"  Positive raw files : {raw_pos}",
        f"  Negative raw files : {raw_neg}",
        "",
        "── AUGMENTATION ─────────────────────────────────────────────────",
        f"  Variants per clip  : {len(AUG_TAGS)}  {AUG_TAGS}",
    ]
    for tag, count in sorted(aug_counter.items()):
        lines.append(f"    {tag:<24}: {count} clips")

    lines += [
        "",
        "── DATASET SUMMARY ──────────────────────────────────────────────",
        f"  Total samples    : {len(meta_rows)}",
        f"  Positive (label=1): {n_pos}",
        f"  Negative (label=0): {n_neg}",
        f"  Neg/Pos ratio    : {ratio}",
        "",
        "── OUTPUT FILES ─────────────────────────────────────────────────",
        f"  Feature CSV  : {FEATURES_CSV}",
        f"  t-SNE plot   : {TSNE_PLOT}",
        f"  This report  : {REPORT_TXT}",
        "",
        "── PERFORMANCE ──────────────────────────────────────────────────",
        f"  Workers          : {max(1, multiprocessing.cpu_count() - 1)} (ProcessPoolExecutor)",
        f"  Total time       : {elapsed_seconds:.1f} s",
        f"  Throughput       : {len(meta_rows) / elapsed_seconds:.1f} samples/s" if elapsed_seconds > 0 else "",
        "",
        "=" * 66,
        "Pipeline tamamlandı ✅",
        "=" * 66,
    ]

    report_text = "\n".join(lines)
    REPORT_TXT.write_text(report_text, encoding="utf-8")
    log.info("[REPORT] Kaydedildi → %s", REPORT_TXT)
    # Also echo to console
    print("\n" + report_text)


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    t_start = time.perf_counter()

    log.info("=" * 66)
    log.info("  Hey Pakize – Full Pipeline  |  SR=%dHz | 39-feat | %d-frame",
             SAMPLE_RATE, MAX_PAD_LEN)
    log.info("=" * 66)

    # ── STEP 1: VAD ────────────────────────────────────────────────────────
    log.info("\n▶  ADIM 1 – Aggressive VAD (top_db=%d)", VAD_TOP_DB)
    step1_vad(RAW_POS, CLEAN_POS, "POZİTİF")
    step1_vad(RAW_NEG, CLEAN_NEG, "NEGATİF")

    # ── STEP 2: Write augmented files to disk (optional/debug) ─────────────
    log.info("\n▶  ADIM 2 – Augmentation (×%d) → diske yaz", len(AUG_TAGS))
    step2_write_augmented(CLEAN_POS, AUG_POS, "POZİTİF")
    step2_write_augmented(CLEAN_NEG, AUG_NEG, "NEGATİF")

    # ── STEP 3: Parallel in-memory feature extraction → CSV ────────────────
    log.info("\n▶  ADIM 3 – 39-Feature Extraction (ProcessPoolExecutor)")
    X, y, meta_rows = step3_parallel_extract()

    # ── STEP 4: t-SNE ──────────────────────────────────────────────────────
    log.info("\n▶  ADIM 4 – t-SNE Görselleştirme")
    step4_tsne(X, y)

    # ── STEP 5: Report ─────────────────────────────────────────────────────
    elapsed = time.perf_counter() - t_start
    log.info("\n▶  ADIM 5 – Pipeline Raporu")
    step5_report(y, meta_rows, elapsed)


if __name__ == "__main__":
    main()
