# Song Recognition (Audio Fingerprinting) - Milestone 1

Identifies a short audio clip from a small database of songs (8 songs included).

## Run (no Python needed)
Double-click **SongRecognizer.exe** (folder `SongRecognizer`, keep the files next to it).
1. The window says `Database ready: 8 songs`.
2. **Identify a clip...** -> choose a file from `samples\clips` (a 3 s clean clip) -> song name,
   confidence, timings, spectrogram with peaks and offset histogram.
3. **Show spectrogram...** -> choose any audio file -> spectrogram (own STFT, Hamming window) with the peaks.
4. **Test random 3 s clip** -> cuts a random clip from the database songs, adds noise (SNR box), identifies it.

## Run from source (one command)
```
pip install -r requirements.txt
python gui.py
```
Command line: `python main.py identify samples/clips/battle_clean_3s.wav`

Rebuild the database after changing songs: `python main.py build samples/songs`

## Build the .exe (Windows)
Double-click / run `build_exe.bat` (needs Python 3.9 + internet once). Result: `dist\SongRecognizer\`.

## Files
| Path | Content |
|---|---|
| `samples/songs/` | the 8 songs of the database |
| `samples/clips/` | 3 s test clips (clean and 5 dB noise) |
| `fingerprints.npz` | prebuilt database |
| `shazam/dsp.py` | FFT, Hamming window, STFT (from scratch) |
| `shazam/fingerprint.py` | peak picking, hash generation |
| `shazam/hashtable.py`, `database.py`, `recognizer.py` | hash table, database, matching |
| `tests/` | unit tests; `numpy.fft` is used there only to verify our FFT |

Music: Battle for Wesnoth and SuperTux (open-source games). Licenses and credits per track are in
their repositories: https://github.com/wesnoth/wesnoth , https://github.com/SuperTux/supertux

## Links

- Demo video: https://cisasuedu-my.sharepoint.com/:v:/r/personal/2022170277_cis_asu_edu_eg/_layouts/15/stream.aspx?id=%2Fpersonal%2F2022170277%5Fcis%5Fasu%5Fedu%5Feg%2FDocuments%2FDocuments%2FScreen%20Recording%202026%2D12%2D13%20123016%2Emp4&share=cQpqT7YC2oVJSrOAvP9uSGl1EgUD0DJNsRE126ThBUwd51kz1A
- Executable (Windows): https://cisasuedu-my.sharepoint.com/:u:/r/personal/2022170277_cis_asu_edu_eg/_layouts/15/onedrive.aspx?id=%2Fpersonal%2F2022170277%5Fcis%5Fasu%5Fedu%5Feg%2FDocuments%2FDocuments%2Fdist%2Ezip&parent=%2Fpersonal%2F2022170277%5Fcis%5Fasu%5Fedu%5Feg%2FDocuments%2FDocuments&share=cQrSI9Zo1jg%5FTqt9eD2kHr4EEgUDfKuaye6UMLJr3g23u%2DNNXg

Extract the whole zip before running SongRecognizer.exe.
