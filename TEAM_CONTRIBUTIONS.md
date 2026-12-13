# Who wrote what

Fill in the names before submitting. Every member must be able to explain their part.

| Part | File(s) | Written by |
|---|---|---|
| Audio loading, mono, resampling | `shazam/audio.py` | |
| FFT, Hamming window, STFT | `shazam/dsp.py` | |
| Peak picking, hash generation | `shazam/fingerprint.py`, `shazam/config.py` | |
| Hash table, database | `shazam/hashtable.py`, `shazam/database.py` | |
| Matching, confidence | `shazam/recognizer.py` | |
| GUI, CLI, plots | `gui.py`, `main.py`, `shazam/plots.py` | |
| Tests, evaluation | `tests/`, `evaluate.py` | |

Third-party libraries (only for file decoding, array arithmetic, plotting): numpy, soundfile, matplotlib.
No library FFT/STFT/spectrogram/fingerprint function is used inside the solution
(`numpy.fft` appears only in `tests/` to verify our FFT).

AI assistance: add here, if your course requires it, which parts were produced with an AI assistant.
