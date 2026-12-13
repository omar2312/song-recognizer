"""Constellation-map peak picking and combinatorial hashing."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import config as cfg
from .dsp import spectrogram_db


def _max_filter(a, radius, axis):
    """Running maximum over a window of 2*radius+1 samples along one axis."""
    pad = [(0, 0)] * a.ndim
    pad[axis] = (radius, radius)
    padded = np.pad(a, pad, constant_values=-np.inf)
    return sliding_window_view(padded, 2 * radius + 1, axis=axis).max(axis=-1)


def find_peaks(spec, peaks_per_sec):
    """Pick strong local maxima of a (frames, bins) dB spectrogram.

    Peaks survive noise well: added noise rarely hides the loudest
    time-frequency points. Only their positions are kept, not their loudness,
    so volume changes have no effect.

    Returns (times, freqs) sorted by time, then frequency.
    """
    local = _max_filter(_max_filter(spec, cfg.PEAK_TIME_RADIUS, 0),
                        cfg.PEAK_FREQ_RADIUS, 1)
    is_peak = (spec == local) & (spec > spec.max() - cfg.PEAK_FLOOR_DB) & (spec > -80)
    is_peak[:, :cfg.MIN_FREQ_BIN] = False
    times, freqs = np.nonzero(is_peak)
    if len(times) == 0:
        return times, freqs

    # Keep the strongest peaks of every one-second block, so quiet passages
    # still get fingerprints and loud passages do not take them all.
    block = max(1, round(cfg.SAMPLE_RATE / cfg.HOP_SIZE))
    group = times // block
    order = np.lexsort((-spec[times, freqs], group))    # by block, loudest first
    sorted_group = group[order]
    rank = np.arange(len(order)) - np.searchsorted(sorted_group, sorted_group)
    chosen = np.sort(order[rank < peaks_per_sec])       # back to time order
    return times[chosen], freqs[chosen]


def make_hashes(times, freqs):
    """Pair each anchor peak with a few peaks that follow it.

    hash = f_anchor (10 bits) | f_target (10 bits) | dt (6 bits)

    A pair is far more distinctive than a single peak, and dt does not depend
    on where in the song the clip was cut.

    Returns (hashes, anchor_times) as int64 arrays.
    """
    n = len(times)
    hashes, anchors = [], []
    used = np.zeros(n, dtype=np.int64)          # targets taken by each anchor
    step = 1
    # Compare every peak with the peak `step` places later, for growing `step`.
    while step < n:
        dt = times[step:] - times[:-step]
        if dt.min() > cfg.MAX_DT:
            break
        ok = ((dt >= cfg.MIN_DT) & (dt <= cfg.MAX_DT)
              & (np.abs(freqs[step:] - freqs[:-step]) <= cfg.MAX_DF)
              & (used[:n - step] < cfg.FAN_OUT))
        i = np.nonzero(ok)[0]
        used[i] += 1
        hashes.append((freqs[i] << 16) | (freqs[i + step] << 6) | dt[i])
        anchors.append(times[i])
        step += 1
    if not hashes:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    return (np.concatenate(hashes).astype(np.int64),
            np.concatenate(anchors).astype(np.int64))


def fingerprint(samples, peaks_per_sec=cfg.DB_PEAKS_PER_SEC):
    """samples (mono, SAMPLE_RATE) -> (hashes, anchor_times, spec, peaks)."""
    spec = spectrogram_db(samples, cfg.WINDOW_SIZE, cfg.HOP_SIZE)
    times, freqs = find_peaks(spec, peaks_per_sec)
    hashes, anchors = make_hashes(times, freqs)
    return hashes, anchors, spec, (times, freqs)
