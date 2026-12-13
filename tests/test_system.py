"""Tests. Run from the project folder:  python -m unittest discover -s tests -v

numpy.fft appears here ONLY as an independent reference to check our own FFT.
"""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shazam import config as cfg                                    # noqa: E402
from shazam.audio import resample, save_wav, load_audio            # noqa: E402
from shazam.database import Database                               # noqa: E402
from shazam.dsp import fft, hamming_window, stft                   # noqa: E402
from shazam.hashtable import HashTable                             # noqa: E402
from shazam.noise import add_noise, white_noise                    # noqa: E402
from shazam.recognizer import recognize                            # noqa: E402


class TestDSP(unittest.TestCase):
    def test_fft_matches_reference(self):
        rng = np.random.default_rng(0)
        for n in (1, 2, 4, 8, 64, 1024, 4096):
            x = rng.standard_normal((3, n)) + 1j * rng.standard_normal((3, n))
            np.testing.assert_allclose(fft(x), np.fft.fft(x), atol=1e-8)

    def test_fft_does_not_change_input(self):
        x = np.arange(8, dtype=np.complex128)
        fft(x)
        np.testing.assert_array_equal(x, np.arange(8))

    def test_fft_rejects_bad_length(self):
        with self.assertRaises(ValueError):
            fft(np.zeros(1000))

    def test_stft_matches_definition(self):
        x = np.random.default_rng(1).standard_normal(200)
        n, h = 32, 8
        got = stft(x, n, h)
        w, k = hamming_window(n), np.arange(n // 2 + 1)
        for m in range(len(got)):
            direct = [np.sum(x[m * h:m * h + n] * w
                             * np.exp(-2j * np.pi * ki * np.arange(n) / n)) for ki in k]
            np.testing.assert_allclose(got[m], direct, atol=1e-9)

    def test_hamming(self):
        np.testing.assert_allclose(hamming_window(1024), np.hamming(1024), atol=1e-12)

    def test_resampler_keeps_tone_and_removes_alias(self):
        for src in (44100, 48000, 22050, 8000):
            t = np.arange(src) / src
            y = resample(np.sin(2 * np.pi * 1000 * t), src, 11025)
            ref = np.sin(2 * np.pi * 1000 * np.arange(len(y)) / 11025)
            np.testing.assert_allclose(y[200:-200], ref[200:-200], atol=0.01)
        t = np.arange(44100) / 44100                 # 8 kHz is above 5512 Hz
        y = resample(np.sin(2 * np.pi * 8000 * t), 44100, 11025)
        self.assertLess(np.max(np.abs(y[200:-200])), 0.01)

    def test_wav_roundtrip(self):
        x = np.sin(np.linspace(0, 100, 4000)) * 0.5
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.wav")
            save_wav(p, x, 8000)
            y, rate = load_audio(p)
        self.assertEqual(rate, 8000)
        np.testing.assert_allclose(x, y, atol=1e-4)


class TestHashTable(unittest.TestCase):
    def test_against_dict(self):
        rng = np.random.default_rng(2)
        keys = np.sort(rng.integers(0, 1 << 26, 20000) // 3)
        table = HashTable.build(keys)
        unique, first, count = np.unique(keys, return_index=True, return_counts=True)
        for key, s, c in zip(unique.tolist(), first.tolist(), count.tolist()):
            self.assertEqual(table.lookup(key), (s, c))
        present = set(unique.tolist())
        for key in rng.integers(0, 1 << 26, 2000).tolist():
            if key not in present:
                self.assertEqual(table.lookup(key)[1], 0)
        self.assertLessEqual(len(unique) / table.size, 0.5)


def _toy_song(seed, seconds=20, rate=cfg.SAMPLE_RATE):
    """Random sequence of chords with harmonics - a stand-in for a real song."""
    rng = np.random.default_rng(seed)
    note = int(0.25 * rate)
    t = np.arange(note) / rate
    parts = []
    for _ in range(int(seconds / 0.25)):
        tone = sum(np.sin(2 * np.pi * f * h * t) / h
                   for f in rng.uniform(150, 1500, 3) for h in (1, 2, 3))
        parts.append(tone * np.exp(-3 * t))
    x = np.concatenate(parts)
    return 0.5 * x / np.max(np.abs(x))


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.files = []
        for i in range(6):
            p = os.path.join(cls.dir.name, f"song{i}.wav")
            save_wav(p, _toy_song(i), cfg.SAMPLE_RATE)
            cls.files.append(p)
        db = Database.build(cls.files[:5], progress=lambda *_: None)
        path = os.path.join(cls.dir.name, "db.npz")
        db.save(path)
        cls.db = Database.load(path)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def clip(self, index, start=7.013, snr=5):
        x = _toy_song(index)
        s = int(start * cfg.SAMPLE_RATE)
        c = x[s:s + 3 * cfg.SAMPLE_RATE]
        rng = np.random.default_rng(index)
        return add_noise(c, white_noise(len(c), rng), snr)

    def test_noisy_clips_are_recognised(self):
        for i in range(5):
            r = recognize(self.db, self.clip(i), cfg.SAMPLE_RATE)
            self.assertTrue(r.matched)
            self.assertEqual(r.title, f"song{i}")
            self.assertAlmostEqual(r.offset_sec, 7.013, delta=0.1)

    def test_unknown_song_is_rejected(self):
        self.assertFalse(recognize(self.db, self.clip(5), cfg.SAMPLE_RATE).matched)

    def test_silence_and_tiny_input(self):
        for x in (np.zeros(3 * cfg.SAMPLE_RATE), np.zeros(10), np.zeros(0)):
            r = recognize(self.db, x, cfg.SAMPLE_RATE)
            self.assertFalse(r.matched)
            self.assertEqual(r.confidence, 0)


if __name__ == "__main__":
    unittest.main()
