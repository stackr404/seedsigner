"""
Dot Map: a BIP-39 mnemonic drawn as a grid of dots.

Each row of the grid is one mnemonic word: its 11-bit BIP-39 wordlist index,
most significant bit on the left. A black (filled) dot is a 1, a white
(empty) dot is a 0. A 24-word seed is a 24 x 11 grid; a 12-word seed is
12 x 11.

The last row holds the end of the entropy plus the BIP-39 checksum (8 bits
for 24 words, 4 bits for 12 words), so a misread grid, or one read upside
down, almost always fails the checksum.

This module is pure Python (no numpy) so that it can be used by the Views
and the test suite; the camera-side grid detection lives in
`seedsigner.helpers.gridreader` and is only imported while scanning.
"""
import hashlib
from dataclasses import dataclass, field
from typing import List, Optional

DOT_MAP_COLUMNS = 11
SUPPORTED_ROW_COUNTS = (24, 12)  # 24- and 12-word seeds

Rows = List[List[int]]



class DotMapError(Exception):
    pass



def mnemonic_to_rows(mnemonic: List[str], wordlist: List[str]) -> Rows:
    """One row of 11 bits (MSB first) per word."""
    if len(mnemonic) not in SUPPORTED_ROW_COUNTS:
        raise DotMapError(f"Dot Maps support 12- and 24-word seeds, not {len(mnemonic)} words")
    rows = []
    for word in mnemonic:
        index = wordlist.index(word)
        rows.append([(index >> (DOT_MAP_COLUMNS - 1 - i)) & 1 for i in range(DOT_MAP_COLUMNS)])
    return rows



def rows_to_indices(rows: Rows) -> List[int]:
    indices = []
    for row in rows:
        if len(row) != DOT_MAP_COLUMNS:
            raise DotMapError(f"Each row must have {DOT_MAP_COLUMNS} dots")
        value = 0
        for bit in row:
            value = (value << 1) | (1 if bit else 0)
        indices.append(value)
    return indices



def rows_to_mnemonic(rows: Rows, wordlist: List[str]) -> List[str]:
    return [wordlist[i] for i in rows_to_indices(rows)]



def checksum_is_valid(rows: Rows) -> bool:
    """BIP-39 checksum: the last ENT/32 bits must equal the start of SHA256(entropy)."""
    if len(rows) not in SUPPORTED_ROW_COUNTS:
        return False
    try:
        bits = "".join(f"{i:011b}" for i in rows_to_indices(rows))
    except DotMapError:
        return False
    checksum_len = len(bits) // 33
    entropy_bits, checksum = bits[:-checksum_len], bits[-checksum_len:]
    entropy = int(entropy_bits, 2).to_bytes(len(entropy_bits) // 8, "big")
    digest = hashlib.sha256(entropy).digest()
    expected = f"{digest[0]:08b}"[:checksum_len]
    return checksum == expected



def rotate_180(rows: Rows) -> Rows:
    """The same grid seen upside down: last row first, each row reversed."""
    return [list(reversed(row)) for row in reversed(rows)]



@dataclass
class DotMapDecodeResult:
    rows: Rows                      # as read from the camera
    is_valid: bool                  # passes the BIP-39 checksum (either way up)
    was_upside_down: bool = False   # only the 180-degree rotation was valid
    mnemonic: Optional[List[str]] = None
    # Set when the grid is a valid seed BOTH ways up (a different seed each way):
    # the seed you get if the card was held upside down. The camera can't tell
    # which is right, so the user has to say.
    upside_down_mnemonic: Optional[List[str]] = None

    @property
    def num_words(self) -> int:
        return len(self.rows)

    @property
    def is_ambiguous(self) -> bool:
        return self.upside_down_mnemonic is not None



def is_ambiguous(rows: Rows) -> bool:
    """
    True if the grid turned upside down is ALSO a valid seed (a different one).
    Happens for about 1 in 16 twelve-word and 1 in 256 twenty-four-word seeds.
    """
    flipped = rotate_180(rows)
    return flipped != rows and checksum_is_valid(rows) and checksum_is_valid(flipped)



def decode_rows(rows: Rows, wordlist: List[str]) -> DotMapDecodeResult:
    """
    Check the BIP-39 checksum as read; if it fails, turn the grid upside down
    and check again (the user may be holding the card the wrong way around).
    If BOTH ways are valid seeds, the result is marked ambiguous.
    """
    rows = [[1 if b else 0 for b in row] for row in rows]
    flipped = rotate_180(rows)
    valid_as_read = checksum_is_valid(rows)
    valid_flipped = flipped != rows and checksum_is_valid(flipped)
    if valid_as_read:
        return DotMapDecodeResult(
            rows, True, False, rows_to_mnemonic(rows, wordlist),
            upside_down_mnemonic=rows_to_mnemonic(flipped, wordlist) if valid_flipped else None)
    if valid_flipped:
        return DotMapDecodeResult(rows, True, True, rows_to_mnemonic(flipped, wordlist))
    return DotMapDecodeResult(rows, False)



@dataclass
class DotMapScanTracker:
    """
    Decides when a sequence of camera reads is trustworthy.

    * A checksum-valid grid must be read `valid_reads` times in a row with the
      same result before it is accepted.
    * A grid that fails the checksum either way up is only reported as an
      error after `invalid_reads` identical reads, so a single bad camera
      frame does not interrupt the scan.
    Any change in what is read (including no grid in view) restarts the count.
    """
    wordlist: List[str]
    valid_reads: int = 2
    invalid_reads: int = 3
    streak: int = 0
    last: Optional[DotMapDecodeResult] = None
    frames: int = field(default=0)

    def add(self, rows: Optional[Rows]) -> Optional[DotMapDecodeResult]:
        """Feed one read (None = no grid). Returns a final result when decided."""
        self.frames += 1
        if rows is None:
            self.streak, self.last = 0, None
            return None
        result = decode_rows(rows, self.wordlist)
        if self.last is not None and self._same(result, self.last):
            self.streak += 1
        else:
            self.streak = 1
        self.last = result
        needed = self.valid_reads if result.is_valid else self.invalid_reads
        return result if self.streak >= needed else None

    @staticmethod
    def _same(a: DotMapDecodeResult, b: DotMapDecodeResult) -> bool:
        if a.is_valid and b.is_valid:
            return a.mnemonic == b.mnemonic  # same seed, whichever way up
        return a.is_valid == b.is_valid and a.rows == b.rows
