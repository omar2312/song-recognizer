"""Audio loading, saving and resampling.

Libraries are used ONLY to decode files (allowed by the project rules).
Mixing to mono and resampling are implemented here.
"""
import os
import shutil
import subprocess
import wave
from math import gcd

import numpy as np

AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".wma")


def load_audio(path):
    """Return (samples, sample_rate); samples is a mono float64 array in [-1, 1]."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No such audio file: {path}")
    errors = []
    # 1) soundfile: WAV, FLAC, OGG and (recent versions) MP3.
    try:
        import soundfile as sf
        data, rate = sf.read(path, dtype="float64", always_2d=True)
        return data.mean(axis=1), rate
    except Exception as exc:                       # noqa: BLE001 - try next decoder
        errors.append(f"soundfile: {exc}")
    # 2) Python's built-in WAV reader.
    if path.lower().endswith(".wav"):
        try:
            return _load_wav(path)
        except Exception as exc:                   # noqa: BLE001
            errors.append(f"wave: {exc}")
    # 3) ffmpeg, if installed (m4a, aac, wma, ...).
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        try:
            return _load_ffmpeg(path)
        except Exception as exc:                   # noqa: BLE001
            errors.append(f"ffmpeg: {exc}")
    raise RuntimeError(f"Could not decode {path}\n  " + "\n  ".join(errors)
                       + "\n  Try: pip install soundfile   (or install ffmpeg)")


def _load_wav(path):
    with wave.open(path, "rb") as wf:
        channels, width = wf.getnchannels(), wf.getsampwidth()
        rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if width == 1:                                  # unsigned 8-bit
        data = (np.frombuffer(raw, np.uint8).astype(np.float64) - 128) / 128
    elif width == 2:
        data = np.frombuffer(raw, "<i2").astype(np.float64) / 32768
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        data = np.where(v >= 1 << 23, v - (1 << 24), v) / float(1 << 23)
    elif width == 4:
        data = np.frombuffer(raw, "<i4").astype(np.float64) / 2147483648
    else:
        raise ValueError(f"unsupported sample width: {width}")
    return data.reshape(-1, channels).mean(axis=1), rate


def _load_ffmpeg(path):
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=sample_rate", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True)
    rate = int(probe.stdout.strip().split(",")[0])
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-f", "f32le", "-"],
        capture_output=True, check=True)
    return np.frombuffer(out.stdout, "<f4").astype(np.float64), rate


def save_wav(path, samples, rate):
    """Write a mono 16-bit PCM WAV file."""
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(rate))
        wf.writeframes(pcm.tobytes())


def resample(x, src_rate, dst_rate, zero_crossings=16):
    """Windowed-sinc polyphase resampler (includes the anti-aliasing filter).

    Output sample n sits at input position n * down / up. Its value is the
    convolution of the input with a low-pass sinc, shifted by the fractional
    part of that position. Only `up` different fractions exist, so one filter
    per fraction (phase) is pre-computed.
    """
    src_rate, dst_rate = int(src_rate), int(dst_rate)
    x = np.asarray(x, dtype=np.float64)
    if src_rate == dst_rate or len(x) == 0:
        return x.copy()
    g = gcd(src_rate, dst_rate)
    up, down = dst_rate // g, src_rate // g

    # Cut-off in cycles per input sample, a bit below the lower Nyquist limit.
    fc = 0.5 * min(1.0, up / down) * 0.95
    half = int(np.ceil(zero_crossings / (2 * fc)))
    k = np.arange(-half + 1, half + 1)                  # tap positions
    d = k[None, :] - (np.arange(up) / up)[:, None]      # (up, taps) distances
    window = 0.54 + 0.46 * np.cos(np.pi * np.clip(d / half, -1, 1))  # Hamming
    h = 2 * fc * np.sinc(2 * fc * d) * window
    h /= h.sum(axis=1, keepdims=True)                   # unity gain at DC

    n_out = (len(x) * up + down - 1) // down
    padded = np.concatenate([np.zeros(half), x, np.zeros(half + 1)])
    y = np.empty(n_out)
    for start in range(0, n_out, 32768):                # chunks keep memory low
        n = np.arange(start, min(start + 32768, n_out), dtype=np.int64)
        base, phase = np.divmod(n * down, up)
        idx = base[:, None] + k[None, :] + half
        y[n] = np.einsum("ij,ij->i", padded[idx], h[phase])
    return y


def load_for_analysis(path, target_rate):
    """Load any audio file as mono at `target_rate`."""
    x, rate = load_audio(path)
    return resample(x, rate, target_rate)
