"""Noise and channel effects used to create realistic test queries."""
import numpy as np


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def white_noise(n, rng):
    return rng.standard_normal(n)


def pink_noise(n, rng, rows=16):
    """Approximate 1/f noise (Voss-McCartney): sum of noises held for 1, 2, 4 ... samples."""
    out = np.zeros(n)
    for r in range(rows):
        step = 1 << r
        out += np.repeat(rng.standard_normal(n // step + 1), step)[:n]
    return out - out.mean()


def add_noise(signal, noise, snr_db):
    """Return signal + noise, with the noise scaled to the requested SNR."""
    noise = np.resize(noise, len(signal))
    gain = rms(signal) / (rms(noise) + 1e-12) / (10 ** (snr_db / 20))
    mixed = signal + gain * noise
    peak = np.max(np.abs(mixed))
    return mixed / peak * 0.99 if peak > 0.99 else mixed


def room_and_phone(signal, rate, rng):
    """Rough simulation of a phone recording: echo, then band-limiting ~100-4000 Hz."""
    length = int(0.25 * rate)
    impulse = rng.standard_normal(length) * np.exp(-np.arange(length) / (0.05 * rate))
    impulse *= 0.5 / np.sqrt(np.sum(impulse ** 2))
    impulse[0] = 1.0                                   # direct sound
    wet = np.convolve(signal, impulse)[:len(signal)]
    taps = np.arange(-100, 101)

    def lowpass(fc):
        h = 2 * fc / rate * np.sinc(2 * fc / rate * taps) * np.hamming(len(taps))
        return h / h.sum()

    h = lowpass(min(4000, 0.45 * rate)) - lowpass(100)   # band-pass FIR
    return np.convolve(wet, h, mode="same")
