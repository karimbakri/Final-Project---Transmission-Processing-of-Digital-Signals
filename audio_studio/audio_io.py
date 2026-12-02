"""
Audio input/output: loading, saving, microphone recording and playback.
"""
from __future__ import annotations

import threading

import numpy as np
import soundfile as sf

from .effects import ensure_2d

OPEN_FILETYPES = [
    ("Audio files", "*.wav *.mp3 *.flac *.ogg *.m4a *.aiff"),
    ("All files", "*.*"),
]
SAVE_FILETYPES = [
    ("WAV", "*.wav"),
    ("FLAC", "*.flac"),
    ("OGG Vorbis", "*.ogg"),
    ("MP3", "*.mp3"),
]


def load_audio(path: str) -> tuple[np.ndarray, int]:
    """Load an audio file -> (float32 array (samples, channels), sample rate)."""
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception:
        # Fallback for formats libsndfile can't read (e.g. m4a), needs ffmpeg.
        import librosa
        data, sr = librosa.load(path, sr=None, mono=False)
        data = data.T if data.ndim == 2 else data
    data = ensure_2d(data)
    if len(data) == 0:
        raise ValueError("The file contains no audio.")
    return data, int(sr)


def save_audio(path: str, audio: np.ndarray, sr: int) -> None:
    """Save audio; the format is chosen from the file extension."""
    sf.write(path, ensure_2d(audio), sr)


class Recorder:
    """Records from the default microphone until stop() is called."""

    def __init__(self) -> None:
        self._stream = None
        self._chunks: list[np.ndarray] = []
        self._lock = threading.Lock()
        self.sr = 44100

    @property
    def is_recording(self) -> bool:
        return self._stream is not None

    def _callback(self, indata, frames, time, status) -> None:
        with self._lock:
            self._chunks.append(indata.copy())

    def start(self, channels: int = 1) -> None:
        import sounddevice as sd
        self.sr = int(sd.query_devices(kind="input")["default_samplerate"])
        self._chunks = []
        self._stream = sd.InputStream(samplerate=self.sr, channels=channels,
                                      dtype="float32", callback=self._callback)
        self._stream.start()

    def stop(self) -> tuple[np.ndarray, int]:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        with self._lock:
            if not self._chunks:
                return np.zeros((0, 1), dtype=np.float32), self.sr
            data = np.concatenate(self._chunks, axis=0)
        return ensure_2d(data), self.sr


class Player:
    """Thin wrapper around sounddevice playback."""

    def play(self, audio: np.ndarray, sr: int) -> None:
        import sounddevice as sd
        sd.stop()
        sd.play(audio, sr)

    def stop(self) -> None:
        import sounddevice as sd
        sd.stop()
