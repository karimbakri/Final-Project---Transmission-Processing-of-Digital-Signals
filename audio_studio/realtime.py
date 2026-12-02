"""
Real-time voice changer.

The microphone is processed in small blocks (512 samples ≈ 12 ms) inside the
audio callback. Because the offline phase-vocoder is too slow for that, pitch
shifting here uses a delay-line ("granular") pitch shifter: two read heads
move through a short buffer at a different speed than the write head, and are
cross-faded with Hann windows so the jumps are inaudible.

LiveProcessor holds all the DSP and has no audio-device code, so it can be
unit-tested without a microphone.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from .effects import (DISTORT_DRIVE, ECHO_DELAY, ECHO_FEEDBACK, RADIO_BAND,
                      ROBOT_FREQ)

BLOCK_SIZE = 512


def _pow2_at_least(n: int) -> int:
    return 1 << int(np.ceil(np.log2(max(n, 2))))


class LiveProcessor:
    """Stateful block-by-block voice processor (mono)."""

    def __init__(self, sr: int, window_ms: float = 40.0) -> None:
        self.sr = sr
        self.semitones = 0.0
        self.fx: str | None = None

        # Pitch shifter state
        self.W = int(sr * window_ms / 1000)               # grain length
        self.L = _pow2_at_least(self.W + 4 * BLOCK_SIZE + 8)
        self.buf = np.zeros(self.L, dtype=np.float32)
        self.wp = 0                                       # write position
        self.phase = 0.0                                  # 0..1 grain phase

        # Robot (ring modulator)
        self.carrier_phase = 0.0

        # Echo (feedback delay)
        self.echo_d = int(ECHO_DELAY * sr)
        self.echo_buf = np.zeros(_pow2_at_least(self.echo_d + 4 * BLOCK_SIZE),
                                 dtype=np.float32)
        self.echo_wp = 0

        # Radio (band-pass with persistent filter state)
        high = min(RADIO_BAND[1], sr / 2 * 0.95)
        self.sos = signal.butter(4, [RADIO_BAND[0], high], btype="bandpass",
                                 fs=sr, output="sos")
        self.zi = np.zeros((self.sos.shape[0], 2))

    def set_params(self, semitones: float, fx: str | None) -> None:
        self.semitones = float(semitones)
        self.fx = fx

    # ------------------------------------------------------------------ DSP
    def _pitch(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        L, W = self.L, self.W
        k = np.arange(n)
        self.buf[(self.wp + k) % L] = x               # write the new block

        if abs(self.semitones) < 1e-6:
            self.wp = (self.wp + n) % L
            return x

        ratio = 2.0 ** (self.semitones / 12.0)
        inc = (1.0 - ratio) / W                       # delay change per sample
        ph = (self.phase + inc * k) % 1.0
        out = np.zeros(n, dtype=np.float32)
        for offset in (0.0, 0.5):                     # two overlapping heads
            p = (ph + offset) % 1.0
            pos = (self.wp + k) - (p * W + 2.0)       # read position (fractional)
            i0 = np.floor(pos).astype(np.int64)
            frac = (pos - i0).astype(np.float32)
            s = self.buf[i0 % L] * (1 - frac) + self.buf[(i0 + 1) % L] * frac
            out += s * (np.sin(np.pi * p) ** 2).astype(np.float32)

        self.phase = (self.phase + inc * n) % 1.0
        self.wp = (self.wp + n) % L
        return out

    def _robot(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        w = 2 * np.pi * ROBOT_FREQ / self.sr
        ph = self.carrier_phase + w * np.arange(n)
        self.carrier_phase = (self.carrier_phase + w * n) % (2 * np.pi)
        return x * np.sin(ph).astype(np.float32) * 1.6

    def _echo(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        L = len(self.echo_buf)
        w = (self.echo_wp + np.arange(n)) % L
        r = (w - self.echo_d) % L
        y = x + ECHO_FEEDBACK * self.echo_buf[r]
        self.echo_buf[w] = y
        self.echo_wp = (self.echo_wp + n) % L
        return y

    def _radio(self, x: np.ndarray) -> np.ndarray:
        y, self.zi = signal.sosfilt(self.sos, x, zi=self.zi)
        return (np.tanh(3 * y) / np.tanh(3)).astype(np.float32)

    @staticmethod
    def _distort(x: np.ndarray) -> np.ndarray:
        return (np.tanh(DISTORT_DRIVE * x) / np.tanh(DISTORT_DRIVE)).astype(np.float32)

    def process(self, x: np.ndarray) -> np.ndarray:
        """Process one mono block and return a block of the same length."""
        x = np.asarray(x, dtype=np.float32)
        y = self._pitch(x)
        if self.fx == "robot":
            y = self._robot(y)
        elif self.fx == "echo":
            y = self._echo(y)
        elif self.fx == "radio":
            y = self._radio(y)
        elif self.fx == "distort":
            y = self._distort(y)
        return np.clip(y, -1.0, 1.0)


class LiveVoiceChanger:
    """Connects LiveProcessor to the default microphone and speakers."""

    def __init__(self) -> None:
        self._stream = None
        self.processor: LiveProcessor | None = None
        self._semitones = 0.0
        self._fx: str | None = None

    @property
    def running(self) -> bool:
        return self._stream is not None

    @staticmethod
    def device_names() -> tuple[str, str]:
        import sounddevice as sd
        return (sd.query_devices(kind="input")["name"],
                sd.query_devices(kind="output")["name"])

    def set_params(self, semitones: float, fx: str | None) -> None:
        self._semitones, self._fx = semitones, fx
        if self.processor is not None:
            self.processor.set_params(semitones, fx)

    def _callback(self, indata, outdata, frames, time, status) -> None:
        try:
            outdata[:, 0] = self.processor.process(indata[:, 0])
            if outdata.shape[1] > 1:
                outdata[:, 1:] = outdata[:, :1]
        except Exception:
            outdata.fill(0)

    def start(self) -> None:
        import sounddevice as sd
        sr = int(sd.query_devices(kind="input")["default_samplerate"])
        self.processor = LiveProcessor(sr)
        self.processor.set_params(self._semitones, self._fx)
        self._stream = sd.Stream(samplerate=sr, blocksize=BLOCK_SIZE,
                                 channels=1, dtype="float32",
                                 latency="low", callback=self._callback)
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
