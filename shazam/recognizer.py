"""Match a short query clip against the database."""
import time
from dataclasses import dataclass, field

import numpy as np

from . import config as cfg
from .audio import load_audio, resample
from .dsp import spectrogram_db
from .fingerprint import find_peaks, make_hashes

_BIAS = 1 << 24        # keeps time offsets positive inside a combined integer


@dataclass
class Result:
    matched: bool                 # passed the decision rule?
    title: str                    # best candidate ("" if no hash matched)
    song_id: int
    confidence: float             # 0 .. 100
    score: int                    # time-aligned hashes of the best song
    runner_up: int                # time-aligned hashes of the second best song
    offset_sec: float             # where in the song the clip starts
    query_hashes: int
    candidates: list = field(default_factory=list)   # [(title, score)], top 5
    timing: dict = field(default_factory=dict)
    # data used by the plots
    spec: np.ndarray = None
    peaks: tuple = None
    offsets: np.ndarray = None    # offsets (frames) of the best song's matches


def confidence_score(score, runner_up):
    """Heuristic reliability measure in percent (NOT a probability).

    margin   : how far the winner is ahead of the runner-up   (1 - s2/s1)
    evidence : whether there are enough aligned hashes at all (saturates at 1)
    """
    if score <= 0:
        return 0.0
    margin = 1.0 - runner_up / score
    evidence = min(1.0, score / (2.0 * cfg.MIN_SCORE))
    return 100.0 * margin * evidence


def query_fingerprints(x):
    """Fingerprints of the clip at every shift in QUERY_SHIFTS."""
    hashes, anchors, first = [], [], None
    for shift in cfg.QUERY_SHIFTS:
        spec = spectrogram_db(x[shift:], cfg.WINDOW_SIZE, cfg.HOP_SIZE)
        peaks = find_peaks(spec, cfg.QUERY_PEAKS_PER_SEC)
        h, a = make_hashes(*peaks)
        hashes.append(h)
        anchors.append(a)
        if first is None:
            first = (spec, peaks)
    pairs = np.unique(np.stack([np.concatenate(hashes),
                                np.concatenate(anchors)], axis=1), axis=0)
    return pairs[:, 0], pairs[:, 1], first


def recognize(db, samples, rate):
    """Identify a mono clip. Returns a Result."""
    t_start = time.perf_counter()
    x = resample(samples, rate, cfg.SAMPLE_RATE)
    hashes, anchors, (spec, peaks) = query_fingerprints(x)
    t_features = time.perf_counter()

    # 1) hash table lookups (one per query fingerprint)
    lookup = db.table.lookup
    keys = hashes.tolist()
    found = [lookup(k) for k in keys]
    t_lookup = time.perf_counter()

    # 2) vote: a correct match has the same  t_song - t_query  for many hashes
    ranges = np.array(found, dtype=np.int64).reshape(-1, 2)
    starts, counts = ranges[:, 0], ranges[:, 1]
    total = int(counts.sum())
    result = Result(False, "", -1, 0.0, 0, 0, 0.0, len(keys), spec=spec,
                    peaks=peaks, offsets=np.empty(0, np.int64))
    if total:
        # expand every (start, count) range into individual posting indices
        posting = np.arange(total) + np.repeat(starts - (np.cumsum(counts) - counts),
                                               counts)
        t_query = np.repeat(anchors, counts)
        songs = db.song_ids[posting]
        offsets = db.times[posting] - t_query
        votes = (songs << 32) | (offsets + _BIAS)
        # count each database fingerprint once per offset, even if two query
        # shifts both found it
        unique = np.unique(np.stack([votes, posting], axis=1), axis=0)
        bins, n = np.unique(unique[:, 0], return_counts=True)
        # the true offset may fall between two frames: merge neighbouring bins
        merged = n.copy()
        adjacent = np.nonzero(np.diff(bins) == 1)[0]
        merged[adjacent] += n[adjacent + 1]
        bin_song = bins >> 32
        best_per_song = np.zeros(len(db.titles), np.int64)
        np.maximum.at(best_per_song, bin_song, merged)

        ranking = np.argsort(-best_per_song, kind="stable")
        best = int(ranking[0])
        score = int(best_per_song[best])
        second = int(best_per_song[ranking[1]]) if len(ranking) > 1 else 0
        winner = np.nonzero((bin_song == best) & (merged == score))[0][0]
        pair = n[winner:winner + 2] if merged[winner] != n[winner] else n[winner:winner + 1]
        offset = (bins[winner] & 0xFFFFFFFF) - _BIAS + int(np.argmax(pair))

        result.title, result.song_id = db.titles[best], best
        result.score, result.runner_up = score, second
        result.offset_sec = max(0.0, float(offset) * cfg.HOP_SIZE / cfg.SAMPLE_RATE)
        result.confidence = confidence_score(score, second)
        result.matched = (score >= cfg.MIN_SCORE
                          and score >= cfg.MIN_RATIO * max(second, 1))
        result.candidates = [(db.titles[i], int(best_per_song[i]))
                             for i in ranking[:5] if best_per_song[i] > 0]
        result.offsets = offsets[songs == best]
    t_end = time.perf_counter()

    result.timing = {
        "feature_ms": 1000 * (t_features - t_start),
        "lookup_ms": 1000 * (t_lookup - t_features),
        "voting_ms": 1000 * (t_end - t_lookup),
        "total_ms": 1000 * (t_end - t_start),
        "lookups": len(keys),
        "avg_lookup_us": 1e6 * (t_lookup - t_features) / max(1, len(keys)),
        "avg_probes": (sum(map(db.table.probes, keys)) / len(keys)) if keys else 0.0,
        "postings_returned": total,
    }
    return result


def recognize_file(db, path):
    t0 = time.perf_counter()
    samples, rate = load_audio(path)
    load_ms = 1000 * (time.perf_counter() - t0)
    result = recognize(db, samples, rate)
    result.timing["load_ms"] = load_ms
    return result


def format_result(result):
    t = result.timing
    lines = ["=" * 62]
    if result.matched:
        m, s = divmod(int(result.offset_sec), 60)
        lines += [f"  Matched song      : {result.title}",
                  f"  Confidence        : {result.confidence:.1f} %",
                  f"  Position in song  : {m}:{s:02d}"]
    else:
        lines += ["  NO RELIABLE MATCH",
                  f"  Confidence        : {result.confidence:.1f} %"]
        if result.title:
            lines.append(f"  Closest candidate : {result.title} (rejected)")
    lines += [f"  Aligned hashes    : {result.score} (runner-up {result.runner_up})",
              "-" * 62]
    if "load_ms" in t:
        lines.append(f"  File loading      : {t['load_ms']:8.2f} ms")
    lines += [f"  Query processing  : {t['feature_ms']:8.2f} ms  (resample, STFT, peaks, hashes)",
              f"  Hash lookups      : {t['lookup_ms']:8.2f} ms  ({t['lookups']} lookups)",
              f"  Offset voting     : {t['voting_ms']:8.2f} ms  ({t['postings_returned']} postings)",
              f"  Total recognition : {t['total_ms']:8.2f} ms",
              f"  Average lookup    : {t['avg_lookup_us']:8.3f} us  "
              f"({t['avg_probes']:.2f} probes on average)",
              "=" * 62]
    if result.candidates:
        lines.append("  Top candidates:")
        lines += [f"    {i}. {title[:45]:45s} {score:5d}"
                  for i, (title, score) in enumerate(result.candidates, 1)]
    return "\n".join(lines)
