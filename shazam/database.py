"""The fingerprint database: build, save, load."""
import os
import time

import numpy as np

from . import config as cfg
from .audio import AUDIO_EXTENSIONS, load_for_analysis
from .fingerprint import fingerprint
from .hashtable import HashTable

_PARAMS = ("SAMPLE_RATE", "WINDOW_SIZE", "HOP_SIZE", "PEAK_FREQ_RADIUS",
           "PEAK_TIME_RADIUS", "PEAK_FLOOR_DB", "MIN_FREQ_BIN",
           "DB_PEAKS_PER_SEC", "FAN_OUT", "MIN_DT", "MAX_DT", "MAX_DF")


def _signature():
    return ";".join(f"{name}={getattr(cfg, name)}" for name in _PARAMS)


def find_audio_files(folder):
    """All audio files below `folder`, sorted by path."""
    found = []
    for root, _, names in os.walk(folder):
        found += [os.path.join(root, n) for n in names
                  if n.lower().endswith(AUDIO_EXTENSIONS)]
    return sorted(found)


def title_of(path):
    return os.path.splitext(os.path.basename(path))[0]


class Database:
    def __init__(self, titles, paths, durations, song_ids, times, table):
        self.titles, self.paths, self.durations = titles, paths, durations
        self.song_ids, self.times, self.table = song_ids, times, table

    @property
    def num_hashes(self):
        return len(self.times)

    @classmethod
    def build(cls, files, progress=print):
        """Fingerprint every file and index all hashes in the hash table."""
        titles, paths, durations = [], [], []
        all_hashes, all_songs, all_times = [], [], []
        for path in files:
            t0 = time.perf_counter()
            try:
                x = load_for_analysis(path, cfg.SAMPLE_RATE)
            except RuntimeError as exc:
                progress(f"  SKIPPED {path}: {exc}")
                continue
            hashes, anchors, _, _ = fingerprint(x, cfg.DB_PEAKS_PER_SEC)
            if len(hashes) == 0:
                progress(f"  SKIPPED {path}: no fingerprints (silent file?)")
                continue
            song = len(titles)
            titles.append(title_of(path))
            paths.append(os.path.abspath(path))
            durations.append(len(x) / cfg.SAMPLE_RATE)
            all_hashes.append(hashes)
            all_times.append(anchors)
            all_songs.append(np.full(len(hashes), song, np.int64))
            progress(f"  [{song + 1:3d}] {titles[-1][:45]:45s} "
                     f"{durations[-1]:6.1f} s  {len(hashes):7d} hashes  "
                     f"({time.perf_counter() - t0:.1f} s)")
        if not titles:
            raise ValueError("No usable audio files were found.")
        keys = np.concatenate(all_hashes)
        order = np.argsort(keys, kind="stable")       # group equal hashes
        progress("Building the hash table ...")
        return cls(titles, paths, durations,
                   np.concatenate(all_songs)[order],
                   np.concatenate(all_times)[order],
                   HashTable.build(keys[order]))

    def save(self, path):
        with open(path, "wb") as f:       # keeps the exact file name given
            self._write(f, os.path.dirname(os.path.abspath(path)))

    def _write(self, f, folder):
        # Song paths are stored relative to the database file when possible, so
        # the project folder / .exe folder can be moved to another computer.
        rel = []
        for p in self.paths:
            try:
                rel.append(os.path.relpath(p, folder))
            except ValueError:            # other drive on Windows
                rel.append(p)
        np.savez_compressed(
            f, signature=_signature(),
            titles=np.array(self.titles), paths=np.array(rel),
            durations=np.array(self.durations),
            song_ids=self.song_ids.astype(np.int32),
            times=self.times.astype(np.int32),
            table_keys=self.table.keys, table_starts=self.table.starts,
            table_counts=self.table.counts)

    @classmethod
    def load(cls, path):
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Database '{path}' not found. Build it first: "
                "python main.py build songs")
        with np.load(path, allow_pickle=False) as d:
            if str(d["signature"]) != _signature():
                raise ValueError("The database was built with other parameters; "
                                 "rebuild it with: python main.py build songs")
            table = HashTable(d["table_keys"], d["table_starts"], d["table_counts"])
            folder = os.path.dirname(os.path.abspath(path))
            paths = [os.path.normpath(os.path.join(folder, p))
                     for p in d["paths"].tolist()]
            return cls(d["titles"].tolist(), paths,
                       d["durations"].tolist(), d["song_ids"].astype(np.int64),
                       d["times"].astype(np.int64), table)
