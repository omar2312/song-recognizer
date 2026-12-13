"""All tunable parameters in one place.

If you change any parameter in the first two groups you MUST rebuild the database.
"""

# --- Audio front end ---------------------------------------------------------
SAMPLE_RATE = 11025      # Hz. Every file is converted to mono at this rate.
WINDOW_SIZE = 1024       # N: STFT window length (93 ms). Must be a power of 2.
HOP_SIZE = 256           # H: step between frames (23 ms, 75 % overlap).

# --- Peak picking (the "constellation map") ---------------------------------
PEAK_FREQ_RADIUS = 10    # a peak must be the maximum within +/- this many bins ...
PEAK_TIME_RADIUS = 5     # ... and within +/- this many frames
PEAK_FLOOR_DB = 60.0     # ignore peaks this far below the loudest point of the file
MIN_FREQ_BIN = 4         # skip DC / mains hum (below about 43 Hz)
DB_PEAKS_PER_SEC = 30    # peak density stored in the database
QUERY_PEAKS_PER_SEC = 45 # queries keep more peaks, because noise adds false ones

# --- Combinatorial hashing ---------------------------------------------------
FAN_OUT = 8              # each anchor peak is paired with up to FAN_OUT targets
MIN_DT = 1               # target zone: 1 ..
MAX_DT = 63              #   .. 63 frames after the anchor (6 bits)
MAX_DF = 100             # and within +/- 100 frequency bins

# --- Matching ----------------------------------------------------------------
# A clip rarely starts exactly on a frame boundary of the stored song, so the
# query is fingerprinted at several sub-hop shifts and the results are merged.
QUERY_SHIFTS = (0, HOP_SIZE // 2)

# Decision rule: accept the best song only if enough hashes line up AND it
# clearly beats the runner-up.
MIN_SCORE = 10           # aligned hashes
MIN_RATIO = 1.8          # best score / second best score
