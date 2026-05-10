"""
04_train_svm.py
Hey Pakize – SVM Model Eğitimi
BM 480 Derin Öğrenme Projesi

Akış:
  1. features/features_mfcc39.csv yükle
  2. Train/test split (%80/%20, stratified)
  3. StandardScaler fit (train'de)
  4. SVM (RBF kernel, probability=True) eğit
  5. Değerlendirme: accuracy, precision, recall, F1, confusion matrix
  6. models/svm_model.pkl + models/scaler.pkl kaydet
  7. reports/training_report.txt kaydet
"""

from __future__ import annotations

import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE: Path = Path(__file__).resolve().parent.parent       # hey_pakize/
FEATURES_CSV: Path = BASE / "features" / "features_mfcc39.csv"
MODEL_OUT: Path = BASE / "models" / "svm_model.pkl"
SCALER_OUT: Path = BASE / "models" / "scaler.pkl"
REPORT_OUT: Path = BASE / "reports" / "training_report.txt"

# ─── Config ───────────────────────────────────────────────────────────────────
TEST_SIZE: float = 0.20
RANDOM_STATE: int = 42
CV_FOLDS: int = 5

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("hey_pakize.train")


def main() -> None:
    t0 = time.perf_counter()

    log.info("=" * 60)
    log.info("  Hey Pakize – SVM Model Eğitimi")
    log.info("=" * 60)

    # ── 1. Load CSV ────────────────────────────────────────────────────────
    if not FEATURES_CSV.exists():
        log.error("CSV bulunamadı: %s", FEATURES_CSV)
        log.error("Önce 03_full_pipeline.py çalıştırın!")
        sys.exit(1)

    log.info("CSV yükleniyor: %s", FEATURES_CSV)
    df = pd.read_csv(FEATURES_CSV)
    log.info("Yüklendi: %d satır, %d sütun", len(df), len(df.columns))

    feat_cols = [c for c in df.columns if c.startswith("feature_")]
    X: np.ndarray = df[feat_cols].values.astype(np.float32)
    y: np.ndarray = df["label"].values.astype(np.int32)

    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    log.info("Pozitif: %d | Negatif: %d | Feature: %d", n_pos, n_neg, X.shape[1])

    # ── 2. Train/Test split ────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    log.info("Train: %d | Test: %d", len(y_train), len(y_test))

    # ── 3. Scale ───────────────────────────────────────────────────────────
    log.info("StandardScaler fit (yalnızca train set üzerinde)…")
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # ── 4. Train SVM ───────────────────────────────────────────────────────
    log.info("SVM (RBF kernel) eğitiliyor…")
    svm = SVC(
        kernel="rbf",
        C=10.0,
        gamma="scale",
        probability=True,        # predict_proba için zorunlu
        class_weight="balanced", # sınıf dengesizliğini düzelt
        random_state=RANDOM_STATE,
    )
    svm.fit(X_train_s, y_train)
    log.info("SVM eğitimi tamamlandı.")

    # ── 5. Evaluate ────────────────────────────────────────────────────────
    y_pred = svm.predict(X_test_s)
    y_proba = svm.predict_proba(X_test_s)[:, 1]

    acc = float((y_pred == y_test).mean())
    f1 = float(f1_score(y_test, y_pred, average="weighted"))
    cm = confusion_matrix(y_test, y_pred)
    report_str = classification_report(
        y_test, y_pred,
        target_names=["Negatif (0)", "Pozitif / Hey Pakize (1)"],
    )

    log.info("Test accuracy : %.4f", acc)
    log.info("Weighted F1   : %.4f", f1)
    log.info("\nClassification Report:\n%s", report_str)
    log.info("Confusion Matrix:\n%s", cm)

    # ── 5b. Cross-validation ───────────────────────────────────────────────
    log.info("%d-fold çapraz doğrulama çalışıyor…", CV_FOLDS)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    X_all_s = scaler.transform(X)
    cv_scores = cross_val_score(svm, X_all_s, y, cv=cv, scoring="f1_weighted", n_jobs=-1)
    log.info("CV F1 : %.4f ± %.4f", cv_scores.mean(), cv_scores.std())

    # ── 6. Save ────────────────────────────────────────────────────────────
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(svm, str(MODEL_OUT))
    joblib.dump(scaler, str(SCALER_OUT))
    log.info("Model kaydedildi → %s", MODEL_OUT)
    log.info("Scaler kaydedildi → %s", SCALER_OUT)

    # ── 7. Text report ─────────────────────────────────────────────────────
    elapsed = time.perf_counter() - t0
    report_lines = [
        "=" * 60,
        "  HEY PAKİZE – EĞİTİM RAPORU",
        f"  Tarih : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 60,
        "",
        "── VERİ ──────────────────────────────────────────────────",
        f"  Toplam örnek  : {len(y)}",
        f"  Pozitif       : {n_pos}",
        f"  Negatif       : {n_neg}",
        f"  Feature boyutu: {X.shape[1]}",
        f"  Train/Test    : {len(y_train)}/{len(y_test)} ({int((1-TEST_SIZE)*100)}/{int(TEST_SIZE*100)}%)",
        "",
        "── MODEL ─────────────────────────────────────────────────",
        "  Algoritma     : SVM (sklearn.svm.SVC)",
        "  Kernel        : RBF",
        "  C             : 10.0",
        "  Gamma         : scale",
        "  class_weight  : balanced",
        "  probability   : True  (predict_proba etkin)",
        "",
        "── SONUÇLAR ──────────────────────────────────────────────",
        f"  Test Accuracy : {acc:.4f}",
        f"  Weighted F1   : {f1:.4f}",
        f"  CV F1 ({CV_FOLDS}-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}",
        "",
        "── SINIFLANDIRMA RAPORU ──────────────────────────────────",
        report_str,
        "── CONFUSION MATRIX ──────────────────────────────────────",
        f"  [[TN={cm[0,0]}  FP={cm[0,1]}]",
        f"   [FN={cm[1,0]}  TP={cm[1,1]}]]",
        "",
        "── ÇIKTILAR ──────────────────────────────────────────────",
        f"  Model  : {MODEL_OUT}",
        f"  Scaler : {SCALER_OUT}",
        "",
        f"  Toplam süre : {elapsed:.1f} s",
        "=" * 60,
        "Eğitim tamamlandı ✅",
        "=" * 60,
    ]
    report_text = "\n".join(report_lines)
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(report_text, encoding="utf-8")
    log.info("Eğitim raporu kaydedildi → %s", REPORT_OUT)
    print("\n" + report_text)


if __name__ == "__main__":
    main()
