#!/usr/bin/env python3
"""Simple desktop interface (Tkinter + Matplotlib).  Run:  python gui.py"""
import os
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from shazam import config as cfg
from shazam.audio import load_audio, load_for_analysis, save_wav
from shazam.database import Database, find_audio_files
from shazam.noise import add_noise, white_noise
from shazam.paths import data_path
from shazam.plots import draw_result, draw_spectrogram
from shazam.recognizer import format_result, recognize, recognize_file

DB_FILE = data_path("fingerprints.npz")
SAMPLES = data_path("samples")


class App:
    def __init__(self, root):
        self.root, self.db, self.busy = root, None, False
        root.title("Song Recognizer - Audio Fingerprinting")
        root.geometry("1100x800")

        bar = ttk.Frame(root, padding=8)
        bar.pack(fill="x")
        self.buttons = [
            ttk.Button(bar, text="1. Build database...", command=self.build),
            ttk.Button(bar, text="Identify a clip...", command=self.identify),
            ttk.Button(bar, text="Test random 3 s clip", command=self.random_test),
            ttk.Button(bar, text="Show spectrogram...", command=self.spectrogram),
        ]
        for b in self.buttons:
            b.pack(side="left", padx=4)
        ttk.Label(bar, text="Noise SNR (dB):").pack(side="left", padx=(16, 4))
        self.snr = tk.StringVar(value="5")
        ttk.Spinbox(bar, from_=-10, to=40, increment=5, width=5,
                    textvariable=self.snr).pack(side="left")

        self.status = tk.StringVar(value="Loading...")
        ttk.Label(root, textvariable=self.status, padding=(12, 2)).pack(fill="x")
        self.headline = tk.StringVar(value="")
        ttk.Label(root, textvariable=self.headline, font=("TkDefaultFont", 16, "bold"),
                  padding=(12, 4)).pack(fill="x")
        self.text = tk.Text(root, height=18, font=("TkFixedFont", 10), padx=12)
        self.text.pack(fill="x", padx=8)
        self.figure = Figure(figsize=(10, 5), dpi=90)
        self.canvas = FigureCanvasTkAgg(self.figure, master=root)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)
        self.run(lambda: Database.load(DB_FILE), self.loaded)

    # Slow work runs in a background thread so the window stays responsive.
    def run(self, work, done):
        if self.busy:
            return
        self.busy = True
        for b in self.buttons:
            b.state(["disabled"])
        box = {}

        def target():
            try:
                box["value"] = work()
            except Exception as exc:               # noqa: BLE001 - shown to user
                box["error"] = exc

        thread = threading.Thread(target=target, daemon=True)
        thread.start()

        def poll():
            if thread.is_alive():
                self.root.after(100, poll)
                return
            self.busy = False
            for b in self.buttons:
                b.state(["!disabled"])
            if "error" in box:
                self.status.set(str(box["error"]))
                if not isinstance(box["error"], FileNotFoundError) or self.db:
                    messagebox.showerror("Error", str(box["error"]))
            else:
                done(box["value"])

        self.root.after(100, poll)

    def loaded(self, db):
        self.db = db
        self.status.set(f"Database ready: {len(db.titles)} songs, "
                        f"{db.num_hashes:,} fingerprints")

    def build(self):
        folder = filedialog.askdirectory(title="Folder that contains the songs")
        if not folder:
            return

        def work():
            files = find_audio_files(folder)
            if not files:
                raise ValueError("No audio files in that folder.")
            db = Database.build(files, progress=print)   # progress in the terminal
            db.save(DB_FILE)
            return db

        self.status.set("Building the database (progress is printed in the terminal)...")
        self.run(work, self.loaded)

    def ready(self):
        if self.db is None:
            messagebox.showinfo("No database", "Build the database first.")
        return self.db is not None and not self.busy

    def identify(self):
        if not self.ready():
            return
        path = filedialog.askopenfilename(
            title="Choose a clip",
            initialdir=os.path.join(SAMPLES, "clips") if os.path.isdir(SAMPLES) else os.getcwd(),
            filetypes=[("Audio", "*.wav *.mp3 *.flac *.ogg *.m4a"), ("All files", "*.*")])
        if path:
            self.status.set("Recognising...")
            self.run(lambda: (recognize_file(self.db, path), ""), self.show)

    def spectrogram(self):
        if self.busy:
            return
        path = filedialog.askopenfilename(
            title="Choose an audio file", initialdir=SAMPLES if os.path.isdir(SAMPLES) else os.getcwd(),
            filetypes=[("Audio", "*.wav *.mp3 *.flac *.ogg *.m4a"), ("All files", "*.*")])
        if not path:
            return
        self.status.set("Computing the spectrogram...")

        def done(x):
            self.status.set(f"Spectrogram of {os.path.basename(path)}")
            self.headline.set("")
            self.text.delete("1.0", "end")
            draw_spectrogram(self.figure, x)
            self.canvas.draw()

        self.run(lambda: load_for_analysis(path, cfg.SAMPLE_RATE), done)

    def random_test(self):
        if not self.ready():
            return
        try:
            snr = float(self.snr.get())
        except ValueError:
            messagebox.showerror("Error", "SNR must be a number.")
            return

        def work():
            rng = np.random.default_rng()
            song = int(rng.integers(len(self.db.titles)))
            if not os.path.isfile(self.db.paths[song]):
                raise FileNotFoundError(
                    "Song files are not next to the database any more; "
                    "rebuild the database from the songs folder.")
            x, rate = load_audio(self.db.paths[song])
            n = min(len(x), 3 * rate)
            start = int(rng.integers(0, len(x) - n + 1))
            clip = add_noise(x[start:start + n], white_noise(n, rng), snr)
            save_wav(data_path("last_test_clip.wav"), clip, rate)
            note = (f"True song: {self.db.titles[song]} at {start / rate:.1f} s, "
                    f"SNR {snr:g} dB (saved as last_test_clip.wav)")
            return recognize(self.db, clip, rate), note

        self.status.set("Recognising...")
        self.run(work, self.show)

    def show(self, value):
        result, note = value
        self.status.set(note or "Done.")
        self.headline.set(f"{result.title}   ({result.confidence:.0f} % confidence)"
                          if result.matched else "No reliable match")
        self.text.delete("1.0", "end")
        self.text.insert("end", format_result(result))
        draw_result(self.figure, result)
        self.canvas.draw()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):       # Arabic song names on Windows
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    window = tk.Tk()
    App(window)
    window.mainloop()
