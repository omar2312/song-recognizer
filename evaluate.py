#!/usr/bin/env python3
"""Measure accuracy, noise robustness, false acceptances and speed.

    python evaluate.py                                  # uses fingerprints.npz
    python evaluate.py --unknown other_songs            # also test rejection
    python evaluate.py --clips 10 --out results

For every song in the database, random 3-second clips are cut, degraded and
recognised. Noise is added after conversion to 11025 Hz, so the stated SNR is
the SNR inside the band the recogniser actually uses.
"""
import argparse
import os
import shutil
import subprocess
import tempfile
import time

import numpy as np
from matplotlib.figure import Figure

from shazam import config as cfg
from shazam.audio import load_audio, resample, save_wav
from shazam.database import Database, find_audio_files, title_of
from shazam.hashtable import HashTable
from shazam.noise import add_noise, pink_noise, rms, room_and_phone, white_noise
from shazam.recognizer import query_fingerprints, recognize

SR = cfg.SAMPLE_RATE


def cut_clips(path, count, seconds, rng):
    """Random clips as (start_sec, original-rate samples, rate); silence is skipped."""
    x, rate = load_audio(path)
    n = int(seconds * rate)
    if len(x) <= n:
        return []
    level, out = rms(x), []
    for _ in range(100 * count):
        s = int(rng.integers(0, len(x) - n))
        if rms(x[s:s + n]) > 0.1 * level:
            out.append((s / rate, x[s:s + n].copy(), rate))
        if len(out) == count:
            break
    return out


def mp3_roundtrip(x, folder):
    wav, mp3 = os.path.join(folder, "a.wav"), os.path.join(folder, "a.mp3")
    save_wav(wav, x, SR)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", wav, "-b:a", "32k", mp3], check=True)
    y, rate = load_audio(mp3)
    return resample(y, rate, SR)


def make_conditions(interference, folder):
    """name -> function(clip_at_SR, rng) that returns the degraded clip."""
    def white(snr):
        return lambda x, r: add_noise(x, white_noise(len(x), r), snr)

    def pink(snr):
        return lambda x, r: add_noise(x, pink_noise(len(x), r), snr)

    conditions = {"clean": lambda x, r: x}
    for snr in (20, 10, 5, 0, -5):
        conditions[f"white noise {snr} dB"] = white(snr)
    for snr in (5, 0):
        conditions[f"pink noise {snr} dB"] = pink(snr)
    conditions["volume x0.05"] = lambda x, r: 0.05 * x
    conditions["phone + room + 10 dB noise"] = \
        lambda x, r: white(10)(room_and_phone(x, SR, r), r)
    if shutil.which("ffmpeg"):
        conditions["MP3 32 kbps"] = lambda x, r: mp3_roundtrip(x, folder)
    if interference:
        def other(x, r):
            noise = interference[int(r.integers(len(interference)))]
            return add_noise(x, noise, 5)
        conditions["other music 5 dB"] = other
    return conditions


def scaling_test(db, queries):
    """Average lookup time and probe count for databases of growing size."""
    keys = np.concatenate([query_fingerprints(q)[0] for q in queries]).tolist()
    full_keys = _posting_keys(db)
    rows = []
    sizes = sorted({max(1, len(db.titles) * k // 5) for k in range(1, 6)})
    for songs in sizes:
        subset = full_keys[db.song_ids < songs]
        table = HashTable.build(subset)
        lookup, best = table.lookup, np.inf
        for _ in range(5):
            t0 = time.perf_counter()
            for k in keys:
                lookup(k)
            best = min(best, time.perf_counter() - t0)
        probes = sum(map(table.probes, keys)) / len(keys)
        rows.append((songs, len(subset), 1e6 * best / len(keys), probes))
    return rows


def _posting_keys(db):
    """Recover the key of every posting from the table."""
    t = db.table
    used = t.keys >= 0
    order = np.argsort(t.starts[used])
    return np.repeat(t.keys[used][order], t.counts[used][order])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="fingerprints.npz")
    ap.add_argument("--unknown", help="folder of songs that are NOT in the database")
    ap.add_argument("--clips", type=int, default=4, help="clips per song")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    db = Database.load(args.db)
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    print(f"Cutting {args.clips} clips from each of {len(db.titles)} songs ...")
    clips = []
    for song, path in enumerate(db.paths):
        clips += [(song, *c) for c in cut_clips(path, args.clips, args.seconds, rng)]
    if not clips:
        raise SystemExit("No clips could be cut (songs shorter than the clip?).")

    unknown, interference = [], []
    if args.unknown:
        known = set(db.titles)
        for path in find_audio_files(args.unknown):
            if title_of(path) in known:
                continue
            cut = cut_clips(path, args.clips + 1, args.seconds, rng)
            if len(cut) > 1:
                interference.append(resample(cut[0][1], cut[0][2], SR))
                unknown += [resample(c, r, SR) for _, c, r in cut[1:]]

    lines = [f"Database: {len(db.titles)} songs, {sum(db.durations) / 60:.1f} minutes, "
             f"{db.num_hashes:,} hashes",
             f"Test clips: {len(clips)} x {args.seconds} s, seed {args.seed}", "",
             f"{'condition':30s} {'top-1':>7s} {'accepted':>9s} {'wrong':>6s} "
             f"{'conf.':>6s}",
             "-" * 63]
    summary = {}
    with tempfile.TemporaryDirectory() as folder:
        for name, effect in make_conditions(interference, folder).items():
            noise_rng = np.random.default_rng(args.seed + 1)
            top1 = accepted = wrong = 0
            conf = []
            for song, _, clip, rate in clips:
                r = recognize(db, effect(resample(clip, rate, SR), noise_rng), SR)
                right = r.song_id == song
                top1 += right
                accepted += right and r.matched
                wrong += (not right) and r.matched
                conf.append(r.confidence)
            n = len(clips)
            summary[name] = (100 * top1 / n, 100 * accepted / n)
            lines.append(f"{name:30s} {100 * top1 / n:6.1f}% {100 * accepted / n:8.1f}% "
                         f"{wrong:6d} {np.mean(conf):5.1f}%")
            print(lines[-1], flush=True)
    lines += ["", "top-1    : the correct song ranked first",
              "accepted : ranked first AND passed the reliability rule (what the app reports)",
              "wrong    : clips for which the app reported a wrong song"]

    if unknown:
        lines += ["", "Rejection of songs that are not in the database"]
        for name, snr in (("clean", None), ("white noise 5 dB", 5)):
            false = 0
            for x in unknown:
                if snr is not None:
                    x = add_noise(x, white_noise(len(x), rng), snr)
                false += recognize(db, x, SR).matched
            lines.append(f"  {name:20s} {false} false matches out of {len(unknown)} "
                         f"({100 * false / len(unknown):.1f} %)")

    # Speed, using original-rate clips so that resampling is included.
    timings = [recognize(db, c, r).timing for _, _, c, r in clips]
    lines += ["", f"Speed (clean {args.seconds} s clips at the file's own sample rate)"]
    for key, label in (("feature_ms", "query processing (ms)"),
                       ("lookup_ms", "hash lookups (ms)"),
                       ("voting_ms", "offset voting (ms)"),
                       ("total_ms", "total recognition (ms)"),
                       ("avg_lookup_us", "average lookup (us)"),
                       ("avg_probes", "average probes"),
                       ("lookups", "lookups per query")):
        v = np.array([t[key] for t in timings])
        lines.append(f"  {label:26s} mean {v.mean():9.2f}   95th pct {np.percentile(v, 95):9.2f}")

    sample = [resample(c, r, SR) for _, _, c, r in clips[::max(1, len(clips) // 20)]]
    rows = scaling_test(db, sample)
    lines += ["", "Lookup cost versus database size (O(1) check)",
              f"  {'songs':>5s} {'hashes':>12s} {'lookup (us)':>12s} {'probes':>7s}"]
    lines += [f"  {s:5d} {h:12,d} {us:12.3f} {p:7.2f}" for s, h, us, p in rows]

    report = "\n".join(lines)
    print("\n" + report)
    with open(os.path.join(args.out, "report.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")

    figure = Figure(figsize=(9, 6), dpi=130)
    ax = figure.subplots()
    names = list(summary)[::-1]
    y = np.arange(len(names))
    ax.barh(y + 0.2, [summary[n][0] for n in names], 0.4, label="top-1", color="#2a78d6")
    ax.barh(y - 0.2, [summary[n][1] for n in names], 0.4, label="accepted", color="#eb6834")
    ax.set_yticks(y, names)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Clips (%)")
    ax.set_title(f"Recognition of {args.seconds:g} s clips, {len(db.titles)} songs")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    figure.tight_layout()
    figure.savefig(os.path.join(args.out, "accuracy.png"))
    print(f"\nSaved {args.out}/report.txt and {args.out}/accuracy.png")


if __name__ == "__main__":
    main()
