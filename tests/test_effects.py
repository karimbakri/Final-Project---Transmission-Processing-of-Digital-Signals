"""
Unit tests for the DSP code (no microphone or speakers needed).
Run from the project folder:  python -m unittest discover tests
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audio_studio import effects                      # noqa: E402
from audio_studio.realtime import BLOCK_SIZE, LiveProcessor  # noqa: E402

SR = 22050


def sine(freq, seconds=1.0, sr=SR):
    t = np.arange(int(sr * seconds)) / sr
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)[:, None]


def dominant_freq(x, sr=SR):
    x = np.asarray(x).reshape(-1)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return np.fft.rfftfreq(len(x), 1 / sr)[np.argmax(spec)]


class TestManipulation(unittest.TestCase):
    def test_reverse_twice_is_identity(self):
        x = np.random.default_rng(0).standard_normal((1000, 2)).astype(np.float32)
        np.testing.assert_array_equal(effects.reverse(effects.reverse(x)), x)

    def test_speed_up_keep_pitch(self):
        y = effects.change_speed(sine(440), SR, 2.0, keep_pitch=True)
        self.assertAlmostEqual(len(y) / SR, 0.5, delta=0.02)
        self.assertAlmostEqual(dominant_freq(y), 440, delta=15)

    def test_slow_down_tape_lowers_pitch(self):
        y = effects.change_speed(sine(440), SR, 0.5, keep_pitch=False)
        self.assertAlmostEqual(len(y) / SR, 2.0, delta=0.02)
        self.assertAlmostEqual(dominant_freq(y), 220, delta=10)

    def test_stereo_preserved(self):
        x = np.hstack([sine(440), sine(660)])
        self.assertEqual(effects.change_speed(x, SR, 1.5).shape[1], 2)

    def test_invalid_speed(self):
        with self.assertRaises(ValueError):
            effects.change_speed(sine(440), SR, 0)


class TestVoice(unittest.TestCase):
    def test_pitch_up_octave(self):
        y = effects.pitch_shift(sine(440), SR, 12)
        self.assertEqual(len(y), SR)
        self.assertAlmostEqual(dominant_freq(y), 880, delta=20)

    def test_all_presets_run_and_stay_in_range(self):
        x = sine(300, 0.5)
        for name, p in effects.PRESETS.items():
            y = effects.apply_voice(x, SR, p["pitch"], p["fx"])
            self.assertTrue(np.all(np.isfinite(y)), name)
            self.assertLessEqual(np.max(np.abs(y)), 1.0, name)

    def test_echo_adds_tail(self):
        y = effects.echo(sine(440, 0.5), SR)
        self.assertGreater(len(y), int(0.5 * SR))


class TestLive(unittest.TestCase):
    def _run(self, semitones, fx=None, freq=440):
        p = LiveProcessor(SR)
        p.set_params(semitones, fx)
        x = sine(freq, 2.0).reshape(-1)
        blocks = [p.process(x[i:i + BLOCK_SIZE]) for i in range(0, len(x), BLOCK_SIZE)]
        for b, i in zip(blocks, range(0, len(x), BLOCK_SIZE)):
            self.assertEqual(len(b), len(x[i:i + BLOCK_SIZE]))
        return np.concatenate(blocks)[SR // 2:]       # skip warm-up

    def test_live_pitch_up_octave(self):
        self.assertAlmostEqual(dominant_freq(self._run(12)), 880, delta=25)

    def test_live_pitch_down(self):
        self.assertAlmostEqual(dominant_freq(self._run(-12)), 220, delta=15)

    def test_live_effects_finite(self):
        for fx in (None, "robot", "echo", "radio", "distort"):
            y = self._run(3, fx)
            self.assertTrue(np.all(np.isfinite(y)))
            self.assertLessEqual(np.max(np.abs(y)), 1.0)


if __name__ == "__main__":
    unittest.main()
