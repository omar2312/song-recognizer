"""Figures for the report / presentation. The STFT shown here is our own."""
import numpy as np

from . import config as cfg


def draw_result(figure, result):
    """Draw spectrogram + constellation and the offset histogram on `figure`."""
    figure.clear()
    top, bottom = figure.subplots(2, 1, gridspec_kw={"height_ratios": [3, 2]})
    spec = result.spec
    duration = len(spec) * cfg.HOP_SIZE / cfg.SAMPLE_RATE
    top.imshow(spec.T, origin="lower", aspect="auto", cmap="magma",
               vmin=spec.max() - 80, vmax=spec.max(),
               extent=[0, duration, 0, cfg.SAMPLE_RATE / 2])
    times, freqs = result.peaks
    top.scatter((times + 0.5) * cfg.HOP_SIZE / cfg.SAMPLE_RATE,
                freqs * cfg.SAMPLE_RATE / cfg.WINDOW_SIZE,
                s=14, facecolors="none", edgecolors="cyan", linewidths=0.9)
    top.set_title("Query spectrogram (own STFT) and constellation peaks")
    top.set_xlabel("Time (s)")
    top.set_ylabel("Frequency (Hz)")

    if len(result.offsets):
        seconds = result.offsets * cfg.HOP_SIZE / cfg.SAMPLE_RATE
        bins = np.arange(seconds.min(), seconds.max() + 1.0, 0.25)
        bottom.hist(seconds, bins=bins if len(bins) > 1 else 10, color="#2a78d6")
    label = result.title[:50] or "-"
    bottom.set_title(f"Time-offset histogram: {label} (a sharp spike = real match)")
    bottom.set_xlabel("t_song - t_query (s)")
    bottom.set_ylabel("Matching hashes")
    figure.tight_layout()


def save_result_plot(result, path):
    from matplotlib.figure import Figure
    figure = Figure(figsize=(10, 7), dpi=120)
    draw_result(figure, result)
    figure.savefig(path)


def draw_spectrogram(figure, samples, title="Spectrogram (own STFT, Hamming window)"):
    """Spectrogram of a mono signal at SAMPLE_RATE with its constellation peaks."""
    from .dsp import spectrogram_db
    from .fingerprint import find_peaks
    figure.clear()
    ax = figure.subplots()
    spec = spectrogram_db(samples, cfg.WINDOW_SIZE, cfg.HOP_SIZE)
    duration = len(spec) * cfg.HOP_SIZE / cfg.SAMPLE_RATE
    image = ax.imshow(spec.T, origin="lower", aspect="auto", cmap="magma",
                      vmin=spec.max() - 80, vmax=spec.max(),
                      extent=[0, duration, 0, cfg.SAMPLE_RATE / 2])
    times, freqs = find_peaks(spec, cfg.DB_PEAKS_PER_SEC)
    ax.scatter((times + 0.5) * cfg.HOP_SIZE / cfg.SAMPLE_RATE,
               freqs * cfg.SAMPLE_RATE / cfg.WINDOW_SIZE,
               s=10, facecolors="none", edgecolors="cyan", linewidths=0.8)
    ax.set_title(f"{title} - {len(times)} peaks")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    figure.colorbar(image, ax=ax, label="dB")
    figure.tight_layout()


def save_spectrogram(samples, path):
    from matplotlib.figure import Figure
    figure = Figure(figsize=(10, 5), dpi=120)
    draw_spectrogram(figure, samples)
    figure.savefig(path)
