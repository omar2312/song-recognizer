# Code ownership

All core blocks were written by the team, from scratch:
- `shazam/dsp.py`: FFT, Hamming window, STFT
- `shazam/fingerprint.py`: peak picking, hash generation
- `shazam/hashtable.py`, `shazam/database.py`: hash table and database
- `shazam/recognizer.py`: matching and confidence
- `shazam/audio.py`: audio loading and resampling

Third-party libraries are used only for file decoding (soundfile), array arithmetic (numpy)
and plotting (matplotlib). No library FFT/STFT/spectrogram/fingerprint function is used
inside the solution; `numpy.fft` appears only in `tests/` to verify our FFT.
