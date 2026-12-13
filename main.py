#!/usr/bin/env python3
"""Command-line interface.

    python main.py build songs                 # index every song in a folder
    python main.py identify clip.wav           # recognise a clip
    python main.py identify clip.wav --plot result.png
    python main.py make-clip song.mp3 --snr 5  # cut a noisy 3 s test clip
    python main.py record                      # 3 s from the microphone
    python main.py spectrogram clip.wav -o spec.png
    python main.py list
"""
import argparse
import sys
import time

import numpy as np

from shazam import config as cfg
from shazam.audio import load_audio, save_wav
from shazam.database import Database, find_audio_files
from shazam.paths import data_path
from shazam.noise import add_noise, white_noise
from shazam.recognizer import format_result, recognize, recognize_file

DEFAULT_DB = data_path("fingerprints.npz")


def cmd_build(args):
    files = find_audio_files(args.folder)
    if not files:
        sys.exit(f"No audio files found in '{args.folder}'.")
    print(f"Found {len(files)} audio files.")
    t0 = time.perf_counter()
    db = Database.build(files)
    db.save(args.db)
    print(f"\nDone: {len(db.titles)} songs, {db.num_hashes:,} hashes, "
          f"{db.table.size:,} slots, {time.perf_counter() - t0:.1f} s -> {args.db}")
    if len(db.titles) < 50:
        print(f"Note: the project asks for 50 songs; you have {len(db.titles)}.")


def show(db, result, plot):
    print(format_result(result))
    if plot:
        from shazam.plots import save_result_plot
        save_result_plot(result, plot)
        print(f"Plot saved to {plot}")


def cmd_identify(args):
    db = Database.load(args.db)
    show(db, recognize_file(db, args.clip), args.plot)


def cmd_make_clip(args):
    x, rate = load_audio(args.song)
    n = int(args.seconds * rate)
    if len(x) < n:
        sys.exit("The song is shorter than the requested clip.")
    rng = np.random.default_rng(args.seed)
    if args.start is None:
        start = int(rng.integers(0, len(x) - n + 1))
    else:
        start = int(args.start * rate)
        if not 0 <= start <= len(x) - n:
            sys.exit("--start is outside the song.")
    clip = x[start:start + n]
    if args.snr is not None:
        clip = add_noise(clip, white_noise(n, rng), args.snr)
    save_wav(args.output, clip, rate)
    print(f"Saved {args.output}: {args.seconds} s starting at {start / rate:.1f} s"
          + (f", white noise at {args.snr} dB SNR" if args.snr is not None else ""))


def cmd_record(args):
    try:
        import sounddevice as sd
    except (ImportError, OSError):
        sys.exit("Recording needs the optional package:  pip install sounddevice")
    db = Database.load(args.db)
    rate = 44100
    print(f"Recording {args.seconds} s ... play the music now.")
    audio = sd.rec(int(args.seconds * rate), samplerate=rate, channels=1)
    sd.wait()
    show(db, recognize(db, audio[:, 0].astype(np.float64), rate), args.plot)


def cmd_spectrogram(args):
    from shazam.audio import load_for_analysis
    from shazam.plots import save_spectrogram
    save_spectrogram(load_for_analysis(args.audio, cfg.SAMPLE_RATE), args.output)
    print(f"Spectrogram saved to {args.output}")


def cmd_list(args):
    db = Database.load(args.db)
    for i, (title, seconds) in enumerate(zip(db.titles, db.durations), 1):
        print(f"{i:3d}. {title}  ({int(seconds // 60)}:{int(seconds % 60):02d})")
    print(f"{len(db.titles)} songs, {db.num_hashes:,} hashes")


def main():
    for stream in (sys.stdout, sys.stderr):      # Arabic song names on Windows
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", default=DEFAULT_DB, help="database file")
    parser = argparse.ArgumentParser(description="Audio fingerprinting song recogniser")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", parents=[common], help="fingerprint a folder of songs")
    p.add_argument("folder")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("identify", parents=[common], help="recognise an audio clip")
    p.add_argument("clip")
    p.add_argument("--plot", help="save spectrogram/histogram figure to this PNG")
    p.set_defaults(func=cmd_identify)

    p = sub.add_parser("make-clip", help="cut a test clip from a song")
    p.add_argument("song")
    p.add_argument("-o", "--output", default="clip.wav")
    p.add_argument("--start", type=float, help="start time in s (default: random)")
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--snr", type=float, help="add white noise at this SNR (dB)")
    p.add_argument("--seed", type=int)
    p.set_defaults(func=cmd_make_clip)

    p = sub.add_parser("record", parents=[common], help="recognise from the microphone")
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--plot")
    p.set_defaults(func=cmd_record)

    p = sub.add_parser("spectrogram", help="save the spectrogram + peaks of a file")
    p.add_argument("audio")
    p.add_argument("-o", "--output", default="spectrogram.png")
    p.set_defaults(func=cmd_spectrogram)

    p = sub.add_parser("list", parents=[common], help="list the songs in the database")
    p.set_defaults(func=cmd_list)

    args = parser.parse_args()
    try:
        args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        sys.exit(f"Error: {exc}")


if __name__ == "__main__":
    main()
