"""A hash table written from scratch (open addressing + linear probing).

Layout
------
slots      : table of size 2^b, load factor <= 0.5
             slot -> (key, start, count)
postings   : all (song_id, time) records, grouped by key; the records of one
             key are the contiguous range [start, start + count).

A lookup hashes the key, probes a few neighbouring slots and returns that range.
The average number of probes does not depend on the number of songs: O(1).
"""
import numpy as np

_GOLDEN = 0x9E3779B97F4A7C15          # 2^64 / golden ratio (Fibonacci hashing)
_MASK64 = (1 << 64) - 1
_EMPTY = -1


class HashTable:
    def __init__(self, keys, starts, counts):
        """Use HashTable.build(); this just wraps ready-made slot arrays."""
        self.keys, self.starts, self.counts = keys, starts, counts
        self.size = len(keys)
        self.shift = 64 - (self.size.bit_length() - 1)
        # memoryview gives fast access to single elements as Python ints
        self._k = memoryview(keys)
        self._s = memoryview(starts)
        self._c = memoryview(counts)

    @classmethod
    def build(cls, sorted_keys):
        """Build from the key column of the postings, already sorted."""
        unique, first, count = np.unique(sorted_keys, return_index=True,
                                         return_counts=True)
        size = 16
        while size < 2 * len(unique):
            size *= 2
        table = cls(np.full(size, _EMPTY, np.int64),
                    np.zeros(size, np.int64), np.zeros(size, np.int64))
        k, s, c = table._k, table._s, table._c
        mask, shift = size - 1, table.shift
        for key, start, n in zip(unique.tolist(), first.tolist(), count.tolist()):
            i = ((key * _GOLDEN) & _MASK64) >> shift
            while k[i] != _EMPTY:                # collision: try the next slot
                i = (i + 1) & mask
            k[i], s[i], c[i] = key, start, n
        return table

    def lookup(self, key):
        """Return (start, count) of the postings for `key`; count 0 if absent."""
        i = ((key * _GOLDEN) & _MASK64) >> self.shift
        k = self._k
        mask = self.size - 1
        while True:
            found = k[i]
            if found == key:
                return self._s[i], self._c[i]
            if found == _EMPTY:
                return 0, 0
            i = (i + 1) & mask

    def probes(self, key):
        """Number of slots inspected for `key` (for performance reports)."""
        i = ((key * _GOLDEN) & _MASK64) >> self.shift
        steps = 1
        while self._k[i] != key and self._k[i] != _EMPTY:
            i = (i + 1) & (self.size - 1)
            steps += 1
        return steps
