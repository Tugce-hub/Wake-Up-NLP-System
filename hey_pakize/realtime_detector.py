"""
realtime_detector.py  –  Hey Pakize Real-Time Wake Word Detector
BM 480 Derin Öğrenme Projesi
Grup: Barış Aslan, Pınar Ünver, Beytullah Tütüncü, Tuğçe Deniz

Architecture:
  ┌──────────────────────────────────────────────────────────────────┐
  │ sounddevice callback (background thread)                         │
  │   └─ fills RingBuffer (2-second rolling window @ 16 kHz)        │
  │         └─ enqueues full windows into AudioQueue (thread-safe)   │
  └──────────────────────────────────────────────────────────────────┘
              ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │ Main thread – inference loop                                     │
  │   1. Dequeue audio window                                        │
  │   2. RMS silence gate  →  skip if below threshold               │
  │   3. VAD trim (top_db=20)                                        │
  │   4. Extract 39-feature MFCC+Δ+ΔΔ  →  flatten (3 393)         │
  │   5. StandardScaler transform                                    │
  │   6. SVM predict_proba  →  trigger if P(wake) > 0.85            │
  │   7. Stop stream  →  play response  →  resume stream            │
  └──────────────────────────────────────────────────────────────────┘

Feature spec (MUST match 03_full_pipeline.py exactly):
  SAMPLE_RATE   = 16 000 Hz
  DURATION      = 2.0 s  →  32 000 samples  →  ~87 STFT frames
  N_MFCC        = 13
  MAX_PAD_LEN   = 87 frames
  N_FEATURES    = 39 × 87 = 3 393
"""

from __future__ import annotations

import logging
import platform
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import sounddevice as sd

# ─── Optional sklearn guard ─────────────────────────────────────────────────
try:
    import joblib
    _JOBLIB_OK = True
except ImportError:
    _JOBLIB_OK = False
    logging.warning("joblib bulunamadı – model yüklenemez.")


# ══════════════════════════════════════════════════════════════════════════════
# Configuration  (must mirror 03_full_pipeline.py exactly)
# ══════════════════════════════════════════════════════════════════════════════

SAMPLE_RATE: int = 16_000
DURATION: float = 2.0
WINDOW_SAMPLES: int = int(SAMPLE_RATE * DURATION)   # 32 000

# Feature config
N_MFCC: int = 13
MAX_PAD_LEN: int = 87
N_FEATURES: int = 39 * MAX_PAD_LEN                  # 3 393

# VAD
VAD_TOP_DB: int = 20

# Silence gate  –  RMS threshold (linear, not dB)
# Signals below this energy are treated as silence and skipped.
# Tune lower (e.g. 0.002) for quiet rooms, higher for noisy environments.
RMS_SILENCE_THRESHOLD: float = 0.005

# Inference
WAKE_PROB_THRESHOLD: float = 0.85        # P(wake word) must exceed this
COOLDOWN_SECONDS: float = 2.0            # minimum gap between consecutive triggers

# Hop size for the ring buffer queue push (how often we run inference)
# 0.5 s → 4 inferences per rolling 2-second window
HOP_SAMPLES: int = int(SAMPLE_RATE * 0.5)

# Paths
BASE: Path = Path(__file__).resolve().parent        # hey_pakize/
MODEL_PATH: Path = BASE / "models" / "svm_model.pkl"
SCALER_PATH: Path = BASE / "models" / "scaler.pkl"
RESPONSE_WAV: Path = BASE / "voice" / "buyrun_dinliyorum.wav"

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("hey_pakize.detector")


# ══════════════════════════════════════════════════════════════════════════════
# Ring Buffer
# ══════════════════════════════════════════════════════════════════════════════

class RingBuffer:
    """
    Thread-safe fixed-length ring buffer backed by a deque.
    Keeps the most recent `capacity` audio samples.
    """

    def __init__(self, capacity: int) -> None:
        self._buf: deque[float] = deque(maxlen=capacity)
        self._lock = threading.Lock()
        self.capacity = capacity

    def extend(self, samples: np.ndarray) -> None:
        with self._lock:
            self._buf.extend(samples.tolist())

    def snapshot(self) -> np.ndarray:
        """Return a copy of the current buffer as a numpy array."""
        with self._lock:
            return np.array(self._buf, dtype=np.float32)

    @property
    def full(self) -> bool:
        with self._lock:
            return len(self._buf) == self.capacity


# ══════════════════════════════════════════════════════════════════════════════
# Audio helpers
# ══════════════════════════════════════════════════════════════════════════════

def compute_rms(y: np.ndarray) -> float:
    """Root-mean-square energy – fast proxy for voice activity."""
    return float(np.sqrt(np.mean(y ** 2)))


def vad_trim(y: np.ndarray) -> np.ndarray:
    """Aggressive VAD: strip leading/trailing silence below (peak - 20 dB)."""
    trimmed, _ = librosa.effects.trim(y, top_db=VAD_TOP_DB)
    return trimmed


def pad_or_crop(y: np.ndarray, n: int = WINDOW_SAMPLES) -> np.ndarray:
    """Fix audio to exactly n samples."""
    if len(y) >= n:
        return y[:n]
    return np.pad(y, (0, n - len(y)), mode="constant")


def extract_features(y: np.ndarray) -> np.ndarray:
    """
    Extract 39-feature MFCC+Δ+ΔΔ vector without time-averaging.

    Steps:
      1. VAD trim
      2. Pad/crop to WINDOW_SAMPLES
      3. Compute 13 MFCCs        → (13, T)
      4. Compute Δ  (order=1)    → (13, T)
      5. Compute ΔΔ (order=2)    → (13, T)
      6. Stack                   → (39, T)
      7. Pad/crop T → MAX_PAD_LEN → (39, 87)
      8. Flatten                 → (3393,)

    Returns
    -------
    np.ndarray  shape (3393,)  float32
    """
    y = pad_or_crop(vad_trim(y))

    mfcc = librosa.feature.mfcc(y=y, sr=SAMPLE_RATE, n_mfcc=N_MFCC)     # (13, T)
    delta = librosa.feature.delta(mfcc, order=1)                           # (13, T)
    delta2 = librosa.feature.delta(mfcc, order=2)                          # (13, T)

    combined = np.vstack([mfcc, delta, delta2])                            # (39, T)

    T = combined.shape[1]
    if T < MAX_PAD_LEN:
        combined = np.pad(combined, ((0, 0), (0, MAX_PAD_LEN - T)), mode="constant")
    else:
        combined = combined[:, :MAX_PAD_LEN]

    return combined.flatten().astype(np.float32)                           # (3393,)


# ══════════════════════════════════════════════════════════════════════════════
# Response player
# ══════════════════════════════════════════════════════════════════════════════

class ResponsePlayer:
    """
    Plays a WAV file synchronously using macOS `afplay` (built-in).
    Falls back to a sounddevice-based player for non-macOS systems.
    No third-party audio library required.
    """

    def __init__(self, wav_path: Path) -> None:
        self._path = wav_path
        if not wav_path.exists():
            log.warning("Yanıt ses dosyası bulunamadı: %s", wav_path)
        else:
            log.info("ResponsePlayer hazır → %s", wav_path)

    def play_and_wait(self) -> None:
        """Block until the response audio finishes playing."""
        if not self._path.exists():
            log.info("🔔 [WAKE WORD TETİKLENDİ] (ses dosyası yok, sessiz devam)")
            time.sleep(0.8)
            return

        # ── macOS: use built-in afplay ─────────────────────────────────
        if platform.system() == "Darwin":
            try:
                log.info("🔔 Yanıt çalınıyor: %s", self._path.name)
                subprocess.run(
                    ["afplay", str(self._path)],
                    check=True,
                    timeout=10,
                )
                return
            except Exception as exc:
                log.error("afplay başarısız: %s", exc)

        # ── Fallback: sounddevice ──────────────────────────────────────
        try:
            import soundfile as sf
            data, sr = sf.read(str(self._path), dtype="float32")
            log.info("🔔 Yanıt çalınıyor (sounddevice): %s", self._path.name)
            sd.play(data, samplerate=sr)
            sd.wait()
        except Exception as exc:
            log.error("Ses çalarken hata: %s – sessiz devam.", exc)
            time.sleep(0.8)


# ══════════════════════════════════════════════════════════════════════════════
# Detector (main class)
# ══════════════════════════════════════════════════════════════════════════════

class WakeWordDetector:
    """
    Real-time wake word detector.

    Usage
    -----
    detector = WakeWordDetector()
    detector.start()        # blocks until KeyboardInterrupt
    """

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        scaler_path: Path = SCALER_PATH,
        response_path: Path = RESPONSE_WAV,
    ) -> None:
        self._model = self._load_model(model_path)
        self._scaler = self._load_scaler(scaler_path)
        self._player = ResponsePlayer(response_path)

        # Thread-safe queue: inference loop reads windows from here
        self._audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=8)
        self._ring_buf = RingBuffer(WINDOW_SAMPLES)

        # Hop counter: push a window every HOP_SAMPLES new samples
        self._hop_counter: int = 0

        # Cooldown state
        self._last_trigger_time: float = 0.0
        self._stream_paused = threading.Event()
        self._stream: Optional[sd.InputStream] = None
        self._stop_event = threading.Event()

    # ── Loaders ───────────────────────────────────────────────────────────

    @staticmethod
    def _load_model(path: Path) -> Optional[object]:
        if not _JOBLIB_OK:
            log.error("joblib yüklü değil; model yüklenemez.")
            return None
        if not path.exists():
            log.error("Model dosyası bulunamadı: %s", path)
            return None
        try:
            model = joblib.load(str(path))
            log.info("SVM modeli yüklendi ← %s", path)
            return model
        except Exception as exc:
            log.error("Model yüklenirken hata: %s", exc)
            return None

    @staticmethod
    def _load_scaler(path: Path) -> Optional[object]:
        if not _JOBLIB_OK:
            return None
        if not path.exists():
            log.warning("Scaler dosyası bulunamadı: %s – ölçekleme atlanacak.", path)
            return None
        try:
            scaler = joblib.load(str(path))
            log.info("Scaler yüklendi ← %s", path)
            return scaler
        except Exception as exc:
            log.error("Scaler yüklenirken hata: %s", exc)
            return None

    # ── sounddevice callback (runs in C audio thread) ─────────────────────

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        """
        Called by sounddevice for each audio block.
        MUST be non-blocking and exception-safe.
        """
        if status:
            log.debug("sounddevice durumu: %s", status)

        if self._stream_paused.is_set():
            return   # response is playing – discard input

        samples: np.ndarray = indata[:, 0].astype(np.float32)   # mono
        self._ring_buf.extend(samples)
        self._hop_counter += len(samples)

        # Push a snapshot every HOP_SAMPLES (non-blocking put)
        if self._ring_buf.full and self._hop_counter >= HOP_SAMPLES:
            self._hop_counter = 0
            snapshot = self._ring_buf.snapshot()
            try:
                self._audio_queue.put_nowait(snapshot)
            except queue.Full:
                pass   # inference is falling behind; silently drop

    # ── Inference loop (main thread) ─────────────────────────────────────

    def _inference_loop(self) -> None:
        """Continuously dequeue audio windows and run inference."""
        log.info("Çıkarım döngüsü başladı. Bekleniyor…")

        while not self._stop_event.is_set():
            try:
                window: np.ndarray = self._audio_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            # ── Fast silence gate ──────────────────────────────────────
            rms = compute_rms(window)
            if rms < RMS_SILENCE_THRESHOLD:
                log.debug("Sessizlik atlandı  (RMS=%.4f)", rms)
                continue

            # ── Cooldown check ────────────────────────────────────────
            now = time.monotonic()
            if now - self._last_trigger_time < COOLDOWN_SECONDS:
                continue

            # ── Feature extraction ────────────────────────────────────
            try:
                features = extract_features(window)               # (3393,)
            except Exception as exc:
                log.warning("Özellik çıkarımı başarısız: %s", exc)
                continue

            # ── Scaling ───────────────────────────────────────────────
            if self._scaler is not None:
                try:
                    features = self._scaler.transform(features.reshape(1, -1))[0]
                except Exception as exc:
                    log.warning("Scaler hatası: %s", exc)

            # ── SVM inference ─────────────────────────────────────────
            if self._model is None:
                log.warning("Model yüklenmemiş – tahmin atlandı.")
                continue

            try:
                proba: np.ndarray = self._model.predict_proba(
                    features.reshape(1, -1)
                )[0]                                              # [P(neg), P(pos)]
                p_wake = float(proba[1])
            except AttributeError:
                # Model does not support predict_proba → fall back to predict
                pred = int(self._model.predict(features.reshape(1, -1))[0])
                p_wake = 1.0 if pred == 1 else 0.0
            except Exception as exc:
                log.warning("Tahmin hatası: %s", exc)
                continue

            log.debug("P(wake)=%.3f  RMS=%.4f", p_wake, rms)

            # ── Wake trigger ──────────────────────────────────────────
            if p_wake >= WAKE_PROB_THRESHOLD:
                log.info(
                    "✅ WAKE WORD TETİKLENDİ  P(wake)=%.3f  RMS=%.4f",
                    p_wake, rms,
                )
                self._last_trigger_time = time.monotonic()
                self._handle_trigger()

    # ── Trigger handler ───────────────────────────────────────────────────

    def _handle_trigger(self) -> None:
        """
        1. Signal callback to discard input (pause logically)
        2. Play response audio synchronously
        3. Clear queue, re-enable input
        """
        self._stream_paused.set()
        log.info("🔇 Mikrofon girişi duraklatıldı (yanıt çalınıyor)…")

        try:
            self._player.play_and_wait()
        finally:
            # Flush stale audio accumulated during playback
            while not self._audio_queue.empty():
                try:
                    self._audio_queue.get_nowait()
                except queue.Empty:
                    break
            self._ring_buf.extend(np.zeros(WINDOW_SAMPLES, dtype=np.float32))
            self._stream_paused.clear()
            log.info("🎙 Dinlemeye devam ediliyor…")

    # ── Public API ────────────────────────────────────────────────────────

    def start(self) -> None:
        """
        Open microphone stream and block on the inference loop.
        Press Ctrl+C to stop.
        """
        self._print_banner()

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=HOP_SAMPLES,
            callback=self._audio_callback,
        ) as self._stream:
            log.info("🎙 Mikrofon akışı açık. Uyandırma kelimesi bekleniyor…")
            log.info("   Durdurmak için Ctrl+C'ye basın.")
            try:
                self._inference_loop()
            except KeyboardInterrupt:
                log.info("\n🛑 Sistem durduruldu.")
            finally:
                self._stop_event.set()

    # ── Helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _print_banner() -> None:
        print("\n" + "=" * 60)
        print("  Hey Pakize – Gerçek Zamanlı Wake Word Dedektörü")
        print("  BM 480 Derin Öğrenme Projesi")
        print("=" * 60)
        print(f"  SR            : {SAMPLE_RATE} Hz")
        print(f"  Pencere       : {DURATION} s  ({WINDOW_SAMPLES} sample)")
        print(f"  Çıkarım aralığı: {HOP_SAMPLES/SAMPLE_RATE*1000:.0f} ms")
        print(f"  Features      : {N_FEATURES}  (39×{MAX_PAD_LEN}: MFCC+Δ+ΔΔ)")
        print(f"  RMS eşiği     : {RMS_SILENCE_THRESHOLD}")
        print(f"  Wake eşiği    : P(wake) ≥ {WAKE_PROB_THRESHOLD}")
        print(f"  Model         : {MODEL_PATH}")
        print(f"  Scaler        : {SCALER_PATH}")
        print(f"  Yanıt         : {RESPONSE_WAV}")
        print("=" * 60 + "\n")


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    detector = WakeWordDetector()
    detector.start()


if __name__ == "__main__":
    main()
