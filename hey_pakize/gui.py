"""
gui.py  –  Hey Pakize Desktop GUI
BM 480 Derin Öğrenme Projesi
Grup: Barış Aslan, Pınar Ünver, Beytullah Tütüncü, Tuğçe Deniz

Çalıştırmak için:
  cd /Users/barisaslan/Desktop/WakeUpProject/hey_pakize
  python gui.py
"""

from __future__ import annotations

import math
import os
import platform
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional

import customtkinter as ctk
import joblib
import librosa
import numpy as np
import sounddevice as sd
from tkinter import messagebox

# ── Feature pipeline config (MUST mirror 03_full_pipeline.py) ─────────────────
SAMPLE_RATE: int = 16_000
DURATION: float = 2.0
WINDOW_SAMPLES: int = int(SAMPLE_RATE * DURATION)      # 32 000
N_MFCC: int = 13
MAX_PAD_LEN: int = 87
N_FEATURES: int = 39 * MAX_PAD_LEN                     # 3 393
VAD_TOP_DB: int = 20
RMS_SILENCE: float = 0.005
WAKE_THRESHOLD: float = 0.85
HOP_SAMPLES: int = int(SAMPLE_RATE * 0.5)              # run inference every 500 ms
COOLDOWN_SECONDS: float = 2.0

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE: Path = Path(__file__).resolve().parent
MODEL_PATH: Path = BASE / "models" / "svm_model.pkl"
SCALER_PATH: Path = BASE / "models" / "scaler.pkl"
RESPONSE_WAV: Path = BASE / "voice" / "buyrun_dinliyorum.wav"

# ── Colors ─────────────────────────────────────────────────────────────────────
C_BG       = "#0d1117"
C_CARD     = "#161b22"
C_BORDER   = "#21262d"
C_BLUE     = "#1f6feb"
C_GREEN    = "#238636"
C_GREEN_LT = "#3fb950"
C_RED      = "#da3633"
C_ORANGE   = "#ffa657"
C_TEXT     = "#e6edf3"
C_MUTED    = "#8b949e"
C_DARK     = "#484f58"

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


# ══════════════════════════════════════════════════════════════════════════════
# Feature Extraction (exact mirror of realtime_detector.py)
# ══════════════════════════════════════════════════════════════════════════════

def _extract_features(y: np.ndarray) -> np.ndarray:
    """39-feature MFCC+Δ+ΔΔ → (3393,) flat. No time-averaging."""
    # VAD
    try:
        y_trim, _ = librosa.effects.trim(y, top_db=VAD_TOP_DB)
        if len(y_trim) > 100:
            y = y_trim
    except Exception:
        pass
    # Pad / crop
    if len(y) >= WINDOW_SAMPLES:
        y = y[:WINDOW_SAMPLES]
    else:
        y = np.pad(y, (0, WINDOW_SAMPLES - len(y)), mode="constant")

    mfcc    = librosa.feature.mfcc(y=y, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
    delta   = librosa.feature.delta(mfcc, order=1)
    delta2  = librosa.feature.delta(mfcc, order=2)
    combined = np.vstack([mfcc, delta, delta2])          # (39, T)

    T = combined.shape[1]
    if T < MAX_PAD_LEN:
        combined = np.pad(combined, ((0, 0), (0, MAX_PAD_LEN - T)), mode="constant")
    else:
        combined = combined[:, :MAX_PAD_LEN]

    return combined.flatten().astype(np.float32)         # (3393,)


def _play_response() -> None:
    """Play the wake-word response audio. macOS: afplay, fallback: sounddevice."""
    if not RESPONSE_WAV.exists():
        return
    if platform.system() == "Darwin":
        try:
            subprocess.run(["afplay", str(RESPONSE_WAV)], check=True, timeout=10)
            return
        except Exception:
            pass
    try:
        import soundfile as sf
        data, sr = sf.read(str(RESPONSE_WAV), dtype="float32")
        sd.play(data, samplerate=sr)
        sd.wait()
    except Exception:
        pass


# ══════════════════════════════════════════════════════════════════════════════
# Animated Canvas Widgets
# ══════════════════════════════════════════════════════════════════════════════

class PulseOrb(ctk.CTkCanvas):
    """Pulsing orb: idle=dark blue ring, listening=animated green glow."""

    RINGS = 3
    RADIUS = 60
    CENTER = 90

    def __init__(self, master, **kw):
        super().__init__(master, width=180, height=180,
                         bg=C_BG, highlightthickness=0, **kw)
        self._phase = 0.0
        self._active = False
        self._p_wake = 0.0
        self._draw()

    def set_active(self, active: bool) -> None:
        self._active = active
        if not active:
            self._p_wake = 0.0

    def set_pwake(self, p: float) -> None:
        self._p_wake = max(0.0, min(1.0, p))

    def _hex(self, r: int, g: int, b: int) -> str:
        return f"#{r:02x}{g:02x}{b:02x}"

    def _lerp_color(self, t: float) -> str:
        """Interpolate from muted blue → vivid green based on p_wake."""
        r = int(31  + (35  - 31)  * t)
        g = int(111 + (134 - 111) * t)
        b = int(235 + (50  - 235) * t)
        return self._hex(r, g, b)

    def _draw(self) -> None:
        self.delete("all")
        cx = cy = self.CENTER

        if self._active:
            self._phase += 0.08
            color = self._lerp_color(self._p_wake)
            for i in range(self.RINGS, 0, -1):
                wave = math.sin(self._phase + i * 0.8) * 0.5 + 0.5
                r = self.RADIUS + i * 14 * wave * (0.4 + self._p_wake * 0.6)
                alpha_val = int(60 * (1 - i / (self.RINGS + 1)) * wave)
                # Canvas doesn't support alpha → fake with size + color
                ring_color = color if i == 1 else C_CARD
                self.create_oval(cx - r, cy - r, cx + r, cy + r,
                                 outline=ring_color, width=2)

            # Core
            self.create_oval(cx - self.RADIUS, cy - self.RADIUS,
                              cx + self.RADIUS, cy + self.RADIUS,
                              fill=C_CARD, outline=color, width=3)
            # Mic icon
            self.create_text(cx, cy, text="🎙", font=("Arial", 30), fill=color)
            self.after(40, self._draw)
        else:
            # Static dark orb
            self.create_oval(cx - self.RADIUS, cy - self.RADIUS,
                             cx + self.RADIUS, cy + self.RADIUS,
                             fill=C_CARD, outline=C_BORDER, width=2)
            self.create_text(cx, cy, text="🎙", font=("Arial", 30), fill=C_MUTED)


class ConfidenceBar(ctk.CTkFrame):
    """Horizontal probability gauge with animated fill."""

    def __init__(self, master, **kw):
        super().__init__(master, fg_color=C_BORDER, corner_radius=8,
                         height=12, **kw)
        self._fill = ctk.CTkFrame(self, fg_color=C_BLUE, corner_radius=8, height=12)
        self._fill.place(relx=0, rely=0, relwidth=0.0, relheight=1.0)
        self._target = 0.0
        self._current = 0.0
        self._animate()

    def set_value(self, v: float) -> None:
        self._target = max(0.0, min(1.0, v))

    def _color(self, v: float) -> str:
        if v >= WAKE_THRESHOLD:
            return C_GREEN
        if v >= 0.5:
            return C_ORANGE
        return C_BLUE

    def _animate(self) -> None:
        # Smooth easing
        self._current += (self._target - self._current) * 0.18
        self._fill.configure(fg_color=self._color(self._current))
        self._fill.place_configure(relwidth=self._current)
        self.after(30, self._animate)


# ══════════════════════════════════════════════════════════════════════════════
# Main Application Window
# ══════════════════════════════════════════════════════════════════════════════

class PakizeGUI(ctk.CTk):

    def __init__(self):
        super().__init__()

        self.title("Hey Pakize  –  Wake Word Assistant")
        self.geometry("720x640")
        self.minsize(720, 640)
        self.configure(fg_color=C_BG)

        self._is_listening = False
        self._last_trigger = 0.0
        self._result_queue: queue.Queue[dict] = queue.Queue(maxsize=8)
        self._stop_evt = threading.Event()
        self._ring_buf: deque[float] = deque(maxlen=WINDOW_SAMPLES)
        self._hop_cnt = 0
        self._model: Optional[object] = None
        self._scaler: Optional[object] = None
        self._stream: Optional[sd.InputStream] = None
        self._log: list[str] = []

        self._build_ui()
        self._load_model()
        self._poll_results()

    # ── UI Construction ───────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        # ── Header ──────────────────────────────────────────────────────────
        hdr = ctk.CTkFrame(self, fg_color=C_CARD, corner_radius=0, height=60)
        hdr.pack(fill="x", side="top")
        hdr.pack_propagate(False)
        ctk.CTkLabel(
            hdr, text="🎙  Hey Pakize",
            font=ctk.CTkFont(family="Inter", size=20, weight="bold"),
            text_color=C_TEXT,
        ).pack(side="left", padx=24, pady=14)
        ctk.CTkLabel(
            hdr, text="Wake Word Detection  ·  BM 480",
            font=ctk.CTkFont(size=12),
            text_color=C_MUTED,
        ).pack(side="left", pady=14)
        self._model_badge = ctk.CTkLabel(
            hdr, text="⚙ Model Yükleniyor…",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=C_ORANGE,
        )
        self._model_badge.pack(side="right", padx=24)

        # ── Main content ──────────────────────────────────────────────────
        body = ctk.CTkFrame(self, fg_color=C_BG)
        body.pack(fill="both", expand=True, padx=20, pady=16)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        # Left panel
        left = ctk.CTkFrame(body, fg_color=C_CARD, corner_radius=14)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        # Orb
        self._orb = PulseOrb(left)
        self._orb.pack(pady=(28, 6))

        # Status label
        self._lbl_status = ctk.CTkLabel(
            left, text="Kapalı",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color=C_RED,
        )
        self._lbl_status.pack()

        # Confidence
        ctk.CTkLabel(left, text="P(Hey Pakize)", font=ctk.CTkFont(size=11),
                     text_color=C_MUTED).pack(pady=(18, 4))
        self._conf_bar = ConfidenceBar(left)
        self._conf_bar.pack(fill="x", padx=20)
        self._lbl_prob = ctk.CTkLabel(
            left, text="—",
            font=ctk.CTkFont(family="JetBrains Mono", size=22, weight="bold"),
            text_color=C_MUTED,
        )
        self._lbl_prob.pack(pady=4)
        self._lbl_rms = ctk.CTkLabel(left, text="RMS: —",
                                     font=ctk.CTkFont(size=11), text_color=C_DARK)
        self._lbl_rms.pack()

        # Threshold slider
        ctk.CTkLabel(left, text=f"Eşik: {WAKE_THRESHOLD:.2f}",
                     font=ctk.CTkFont(size=11), text_color=C_MUTED).pack(pady=(14, 0))
        self._thr_var = ctk.DoubleVar(value=WAKE_THRESHOLD)
        self._thr_slider = ctk.CTkSlider(
            left, from_=0.50, to=0.99, number_of_steps=49,
            variable=self._thr_var,
            button_color=C_BLUE, progress_color=C_BLUE,
            command=self._on_threshold_change,
        )
        self._thr_slider.pack(fill="x", padx=20, pady=(4, 20))

        # Toggle button
        self._btn = ctk.CTkButton(
            left, text="▶  Dinlemeyi Başlat",
            font=ctk.CTkFont(size=14, weight="bold"),
            height=46, corner_radius=23,
            fg_color=C_BLUE, hover_color="#388bfd",
            command=self._toggle,
        )
        self._btn.pack(fill="x", padx=20, pady=(0, 24))

        # Right panel
        right = ctk.CTkFrame(body, fg_color=C_BG)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(0, weight=0)
        right.rowconfigure(1, weight=1)
        right.rowconfigure(2, weight=0)
        right.columnconfigure(0, weight=1)

        # Metrics row
        metrics = ctk.CTkFrame(right, fg_color=C_BG)
        metrics.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        metrics.columnconfigure((0, 1, 2), weight=1)

        def _metric(parent, label, value_attr, col):
            card = ctk.CTkFrame(parent, fg_color=C_CARD, corner_radius=10)
            card.grid(row=0, column=col, sticky="ew", padx=4)
            ctk.CTkLabel(card, text=label, font=ctk.CTkFont(size=10),
                         text_color=C_MUTED).pack(pady=(10, 0))
            lbl = ctk.CTkLabel(card, text="—", font=ctk.CTkFont(size=18, weight="bold"),
                               text_color=C_TEXT)
            lbl.pack(pady=(0, 10))
            setattr(self, value_attr, lbl)

        _metric(metrics, "TOPLAM TETİKLEME", "_lbl_triggers", 0)
        _metric(metrics, "SON TETİKLEME", "_lbl_last", 1)
        _metric(metrics, "ÇERÇEVELENMİŞ", "_lbl_frames", 2)

        self._trigger_count = 0
        self._frame_count = 0

        # Detection log
        log_frame = ctk.CTkFrame(right, fg_color=C_CARD, corner_radius=14)
        log_frame.grid(row=1, column=0, sticky="nsew", pady=(0, 10))
        ctk.CTkLabel(
            log_frame, text="📋  Tespit Geçmişi",
            font=ctk.CTkFont(size=13, weight="bold"), text_color=C_TEXT,
        ).pack(anchor="w", padx=16, pady=(12, 4))
        self._log_box = ctk.CTkTextbox(
            log_frame, fg_color=C_BG, text_color=C_TEXT,
            font=ctk.CTkFont(family="JetBrains Mono", size=12),
            corner_radius=8, state="disabled",
        )
        self._log_box.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        # Info row
        info = ctk.CTkFrame(right, fg_color=C_CARD, corner_radius=10)
        info.grid(row=2, column=0, sticky="ew")
        self._lbl_debug = ctk.CTkLabel(
            info, text="Model bekleniyor…",
            font=ctk.CTkFont(size=11), text_color=C_MUTED,
        )
        self._lbl_debug.pack(padx=14, pady=10)

    # ── Model loading ───────────────────────────────────────────────────────

    def _load_model(self) -> None:
        def _load():
            try:
                m = joblib.load(str(MODEL_PATH))
                s = joblib.load(str(SCALER_PATH))
                self._model = m
                self._scaler = s
                self.after(0, self._on_model_ready)
            except FileNotFoundError:
                self.after(0, self._on_model_missing)
            except Exception as exc:
                self.after(0, lambda: messagebox.showerror("Hata", f"Model yüklenemedi:\n{exc}"))

        threading.Thread(target=_load, daemon=True).start()

    def _on_model_ready(self) -> None:
        self._model_badge.configure(text="✅ Model Hazır", text_color=C_GREEN_LT)
        self._lbl_debug.configure(text="Model yüklendi. Dinlemeyi başlatabilirsiniz.")
        self._btn.configure(state="normal")

    def _on_model_missing(self) -> None:
        self._model_badge.configure(text="❌ Model Bulunamadı", text_color=C_RED)
        self._lbl_debug.configure(
            text="models/svm_model.pkl bulunamadı  →  04_train_svm.py çalıştırın")
        self._btn.configure(state="disabled")

    # ── Toggle ────────────────────────────────────────────────────────────────

    def _toggle(self) -> None:
        if not self._is_listening:
            self._start()
        else:
            self._stop()

    def _start(self) -> None:
        self._is_listening = True
        self._stop_evt.clear()
        self._ring_buf.clear()
        self._hop_cnt = 0

        self._btn.configure(text="⏹  Durdur", fg_color=C_RED, hover_color="#f85149")
        self._lbl_status.configure(text="Dinleniyor…", text_color=C_GREEN_LT)
        self._orb.set_active(True)

        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1,
            dtype="float32", blocksize=HOP_SAMPLES,
            callback=self._audio_cb,
        )
        self._stream.start()
        threading.Thread(target=self._inference_loop, daemon=True).start()

    def _stop(self) -> None:
        self._is_listening = False
        self._stop_evt.set()
        if self._stream:
            try:
                self._stream.stop(); self._stream.close()
            except Exception:
                pass
            self._stream = None

        self._btn.configure(text="▶  Dinlemeyi Başlat", fg_color=C_BLUE,
                            hover_color="#388bfd")
        self._lbl_status.configure(text="Kapalı", text_color=C_RED)
        self._orb.set_active(False)
        self._conf_bar.set_value(0.0)
        self._lbl_prob.configure(text="—", text_color=C_MUTED)
        self._lbl_rms.configure(text="RMS: —")

    # ── Audio callback (C audio thread) ──────────────────────────────────────

    def _audio_cb(self, indata, frames, time_info, status) -> None:
        samples = indata[:, 0].astype(np.float32)
        self._ring_buf.extend(samples.tolist())
        self._hop_cnt += len(samples)

        if len(self._ring_buf) == WINDOW_SAMPLES and self._hop_cnt >= HOP_SAMPLES:
            self._hop_cnt = 0
            try:
                self._result_queue.put_nowait({"audio": np.array(self._ring_buf, dtype=np.float32)})
            except queue.Full:
                pass

    # ── Inference loop (background thread) ────────────────────────────────────

    def _inference_loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                item = self._result_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            window = item["audio"]
            rms = float(np.sqrt(np.mean(window ** 2)))

            self.after(0, lambda r=rms: self._lbl_rms.configure(
                text=f"RMS: {r:.4f}  {'– sessizlik' if r < RMS_SILENCE else ''}"))

            if rms < RMS_SILENCE:
                self.after(0, lambda: self._update_prob(0.0))
                continue

            now = time.monotonic()
            if now - self._last_trigger < COOLDOWN_SECONDS:
                self.after(0, lambda: self._lbl_debug.configure(
                    text="↺ Cooldown bekleniyor…", text_color=C_MUTED))
                continue

            # Feature extraction + inference
            try:
                feats = _extract_features(window)
                feats_s = self._scaler.transform(feats.reshape(1, -1))[0]
                proba = self._model.predict_proba(feats_s.reshape(1, -1))[0]
                p_wake = float(proba[1])

                thr = self._thr_var.get()
                self.after(0, lambda p=p_wake: self._update_prob(p))

                if p_wake >= thr:
                    self._last_trigger = now
                    self.after(0, lambda p=p_wake: self._on_wake(p))
                else:
                    self.after(0, lambda p=p_wake: self._lbl_debug.configure(
                        text=f"Analiz edildi  ·  P(wake) = {p:.3f}  ·  Eşik: {thr:.2f}",
                        text_color=C_MUTED))
            except Exception as exc:
                self.after(0, lambda e=exc: self._lbl_debug.configure(
                    text=f"Çıkarım hatası: {e}", text_color=C_RED))

    # ── Wake word handler ─────────────────────────────────────────────────----

    def _on_wake(self, p_wake: float) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self._trigger_count += 1
        self._frame_count += 1

        # Update metrics
        self._lbl_triggers.configure(text=str(self._trigger_count))
        self._lbl_last.configure(text=ts)
        self._lbl_frames.configure(text=str(self._frame_count))

        # Status flash
        self._lbl_status.configure(text="HEY PAKİZE! 🟢",
                                   text_color=C_GREEN_LT,
                                   font=ctk.CTkFont(size=16, weight="bold"))
        self._lbl_debug.configure(
            text=f"✅ Wake Word Tetiklendi!  P = {p_wake:.3f}", text_color=C_GREEN_LT)

        # Log
        self._append_log(f"✅  {ts}  →  P(wake) = {p_wake:.3f}")

        # Play audio in background (don't block UI)
        threading.Thread(target=_play_response, daemon=True).start()

        # Reset status after 2.5 s
        def _reset():
            if self._is_listening:
                self._lbl_status.configure(text="Dinleniyor…", text_color=C_GREEN_LT,
                                           font=ctk.CTkFont(size=16, weight="bold"))
                self._lbl_debug.configure(text="Yeniden dinliyor…", text_color=C_MUTED)
        self.after(2500, _reset)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _update_prob(self, p: float) -> None:
        self._conf_bar.set_value(p)
        self._orb.set_pwake(p)
        color = C_GREEN_LT if p >= self._thr_var.get() else (C_ORANGE if p >= 0.5 else C_MUTED)
        self._lbl_prob.configure(text=f"{p:.3f}" if p > 0 else "—", text_color=color)

    def _on_threshold_change(self, val: float) -> None:
        self._thr_slider.master.children  # no-op
        # Update the label that says "Eşik: X"
        for w in self._thr_slider.master.winfo_children():
            if isinstance(w, ctk.CTkLabel) and "Eşik" in (w.cget("text") or ""):
                w.configure(text=f"Eşik: {val:.2f}")
                break

    def _append_log(self, msg: str) -> None:
        self._log.insert(0, msg)
        self._log_box.configure(state="normal")
        self._log_box.delete("1.0", "end")
        self._log_box.insert("end", "\n".join(self._log[:40]))
        self._log_box.configure(state="disabled")
        self._log_box.see("1.0")

    def _poll_results(self) -> None:
        """UI pulse – keeps things alive; no extra work needed here."""
        self.after(100, self._poll_results)


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    app = PakizeGUI()
    app.mainloop()


if __name__ == "__main__":
    main()
