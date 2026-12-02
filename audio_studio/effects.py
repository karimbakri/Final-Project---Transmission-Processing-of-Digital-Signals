"""
Offline (file-based) audio effects.

Every function takes and returns a float32 NumPy array shaped
(samples, channels), so mono and stereo audio go through the same code.
"""
from __future__ import annotations

import numpy as np
import librosa
from scipy import signal

# ---------------------------------------------------------------------------
# Effect parameters (shared with the real-time module so both sound alike)
# ---------------------------------------------------------------------------
ROBOT_FREQ = 40.0        # Hz, ring-modulator carrier (classic "Dalek" robot)
ECHO_DELAY = 0.25        # seconds between repeats
ECHO_FEEDBACK = 0.45     # loudness of each repeat relative to the previous one
ECHO_REPEATS = 6
RADIO_BAND = (300.0, 3400.0)   # Hz, telephone / walkie-talkie band
DISTORT_DRIVE = 4.0

# Voice presets: pitch shift in semitones + an optional extra effect.
PRESETS: dict[str, dict] = {
    "Normal":    {"pitch": 0,  "fx": None},
    "Chipmunk":  {"pitch": 8,  "fx": None},
    "Deep":      {"pitch": -5, "fx": None},
    "Monster":   {"pitch": -9, "fx": "distort"},
    "Robot":     {"pitch": 0,  "fx": "robot"},
    "Alien":     {"pitch": 5,  "fx": "robot"},
    "Echo Hall": {"pitch": 0,  "fx": "echo"},
    "Radio":     {"pitch": 0,  "fx": "radio"},
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def ensure_2d(audio: np.ndarray) -> np.ndarray:
    """Return audio as float32 with shape (samples, channels)."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        audio = audio[:, None]
    return audio


def _per_channel(func, audio: np.ndarray) -> np.ndarray:
    """Apply a 1-D function to every channel and stack the results."""
    audio = ensure_2d(audio)
    channels = [np.asarray(func(audio[:, c]), dtype=np.float32)
                for c in range(audio.shape[1])]
    return np.stack(channels, axis=1)


def normalize(audio: np.ndarray, peak: float = 0.98) -> np.ndarray:
    """Scale down only if the signal would clip."""
    m = float(np.max(np.abs(audio))) if audio.size else 0.0
    if m > peak:
        audio = audio * (peak / m)
    return audio.astype(np.float32)


# ---------------------------------------------------------------------------
# Audio manipulation
# ---------------------------------------------------------------------------
def reverse(audio: np.ndarray) -> np.ndarray:
    """Play the audio backwards."""
    return ensure_2d(audio)[::-1].copy()


def change_speed(audio: np.ndarray, sr: int, factor: float,
                 keep_pitch: bool = True) -> np.ndarray:
    """
    Speed audio up (factor > 1) or slow it down (factor < 1).

    keep_pitch=True  -> time-stretch (phase vocoder): tempo changes, pitch stays.
    keep_pitch=False -> "tape" style resampling: pitch rises/falls with speed.
    """
    if factor <= 0:
        raise ValueError("Speed factor must be positive.")
    audio = ensure_2d(audio)
    if abs(factor - 1.0) < 1e-6:
        return audio.copy()

    if keep_pitch:
        out = _per_channel(
            lambda x: librosa.effects.time_stretch(x, rate=factor), audio)
    else:
        # Treat the audio as if recorded at sr*factor and resample back to sr.
        out = _per_channel(
            lambda x: librosa.resample(x, orig_sr=sr * factor, target_sr=sr),
            audio)
    return normalize(out)


def pitch_shift(audio: np.ndarray, sr: int, semitones: float) -> np.ndarray:
    """Shift pitch by a number of semitones without changing the duration."""
    audio = ensure_2d(audio)
    if abs(semitones) < 1e-6:
        return audio.copy()
    return _per_channel(
        lambda x: librosa.effects.pitch_shift(x, sr=sr, n_steps=semitones),
        audio)


# ---------------------------------------------------------------------------
# Extra voice effects
# ---------------------------------------------------------------------------
def robot(audio: np.ndarray, sr: int) -> np.ndarray:
    """Ring modulation: multiply the voice by a low-frequency sine wave."""
    audio = ensure_2d(audio)
    t = np.arange(len(audio)) / sr
    carrier = np.sin(2 * np.pi * ROBOT_FREQ * t).astype(np.float32)
    return audio * carrier[:, None] * 1.6


def echo(audio: np.ndarray, sr: int) -> np.ndarray:
    """Add decaying repeats; the output is longer so the tail is not cut."""
    audio = ensure_2d(audio)
    d = int(ECHO_DELAY * sr)
    n = len(audio)
    out = np.zeros((n + d * ECHO_REPEATS, audio.shape[1]), dtype=np.float32)
    for k in range(ECHO_REPEATS + 1):
        out[k * d:k * d + n] += audio * (ECHO_FEEDBACK ** k)
    return out


def radio(audio: np.ndarray, sr: int) -> np.ndarray:
    """Band-pass to the telephone band, then soft-clip for a gritty radio sound."""
    audio = ensure_2d(audio)
    high = min(RADIO_BAND[1], sr / 2 * 0.95)
    sos = signal.butter(4, [RADIO_BAND[0], high], btype="bandpass",
                        fs=sr, output="sos")
    y = signal.sosfiltfilt(sos, audio, axis=0)
    return (np.tanh(3 * y) / np.tanh(3)).astype(np.float32)


def distort(audio: np.ndarray, sr: int) -> np.ndarray:
    """Soft-clipping distortion (tanh waveshaper)."""
    audio = ensure_2d(audio)
    return (np.tanh(DISTORT_DRIVE * audio) / np.tanh(DISTORT_DRIVE)).astype(np.float32)


FX = {"robot": robot, "echo": echo, "radio": radio, "distort": distort}


def apply_voice(audio: np.ndarray, sr: int, semitones: float,
                fx: str | None = None) -> np.ndarray:
    """Voice changer: pitch shift followed by an optional effect."""
    y = pitch_shift(audio, sr, semitones)
    if fx:
        if fx not in FX:
            raise ValueError(f"Unknown effect: {fx}")
        y = FX[fx](y, sr)
    return normalize(y)
