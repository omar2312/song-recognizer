"""FFT and STFT written from scratch.

No numpy.fft, no scipy, no spectrogram helpers. NumPy is used only for array
arithmetic.
"""
import numpy as np

_cache = {}


def _plan(n):
    """Bit-reversal permutation and twiddle factors for an n-point FFT."""
    if n not in _cache:
        bits = n.bit_length() - 1
        index = np.arange(n)
        reverse = np.zeros(n, dtype=np.int64)
        for b in range(bits):
            reverse |= ((index >> b) & 1) << (bits - 1 - b)
        twiddles = []
        size = 2
        while size <= n:
            twiddles.append(np.exp(-2j * np.pi * np.arange(size // 2) / size))
            size *= 2
        _cache[n] = (reverse, twiddles)
    return _cache[n]


def fft(x):
    """Iterative radix-2 decimation-in-time FFT along the last axis.

    X[k] = sum_{n=0}^{N-1} x[n] * exp(-j 2 pi k n / N),   N a power of two.

    Complexity O(N log2 N). Many signals (rows) can be transformed at once.

    Butterfly at each stage, for a block of length `size`:
        X[k]          = E[k] + W^k * O[k]
        X[k + size/2] = E[k] - W^k * O[k],     W = exp(-j 2 pi / size)
    """
    x = np.asarray(x)
    n = x.shape[-1]
    if n < 1 or n & (n - 1):
        raise ValueError(f"FFT length must be a power of two, got {n}")
    reverse, twiddles = _plan(n)
    out = x[..., reverse].astype(np.complex128)   # a reordered copy
    lead = out.shape[:-1]
    size = 2
    for w in twiddles:
        half = size // 2
        blocks = out.reshape(*lead, n // size, size)    # a view into `out`
        even = blocks[..., :half]
        odd = blocks[..., half:] * w
        blocks[..., half:] = even - odd
        even += odd
        size *= 2
    return out


def hamming_window(n):
    """w[i] = 0.54 - 0.46 cos(2 pi i / (N - 1))."""
    if n == 1:
        return np.ones(1)
    return 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(n) / (n - 1))


def stft(x, window_size, hop_size, batch=512):
    """Short-Time Fourier Transform.

    X[m, k] = sum_{n=0}^{N-1} x[n + m H] w[n] exp(-j 2 pi k n / N)

    Returns a complex array of shape (frames, N/2 + 1). Only non-negative
    frequencies are kept, because the input is real.
    """
    x = np.asarray(x, dtype=np.float64)
    if len(x) < window_size:                       # pad very short inputs
        x = np.pad(x, (0, window_size - len(x)))
    frames = 1 + (len(x) - window_size) // hop_size
    window = hamming_window(window_size)
    bins = window_size // 2 + 1
    result = np.empty((frames, bins), dtype=np.complex128)
    offsets = np.arange(window_size)
    for start in range(0, frames, batch):
        m = np.arange(start, min(start + batch, frames))
        segment = x[m[:, None] * hop_size + offsets] * window
        result[m] = fft(segment)[:, :bins]
    return result


def spectrogram_db(x, window_size, hop_size):
    """Magnitude of the STFT in decibels, shape (frames, bins)."""
    return 20 * np.log10(np.abs(stft(x, window_size, hop_size)) + 1e-10)
