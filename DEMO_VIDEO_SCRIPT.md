# Demo video (about 2 minutes) - record with Win+G or OBS

1. (10 s) Show the folder, double-click `SongRecognizer.exe`. Window: `Database ready: 8 songs`.
2. (30 s) **Show spectrogram...** -> `samples\songs\battle.ogg`. Say: own STFT, Hamming window, N=1024, hop 256;
   circles = peaks used for the hashes.
3. (40 s) **Identify a clip...** -> `battle_clean_3s.wav`. Show song name, confidence, position, timings.
   Repeat with `journeys_end_clean_3s.wav` and `northerners_clean_3s.wav`.
4. (20 s) Optional: `wanderer_noisy_5dB_3s.wav` (noise) and **Test random 3 s clip**.
5. (10 s) Show the code: `shazam/dsp.py` (fft, stft) and `fingerprint.py` (peaks, hashes), and run
   `python -m unittest discover -s tests` (FFT matches numpy.fft).
