from embit import bip39

from seedsigner.models.dot_map import (DotMapError, DotMapScanTracker, checksum_is_valid,
                                       decode_rows, mnemonic_to_rows, rotate_180, rows_to_mnemonic)
from seedsigner.models.seed import Seed

import pytest

WORDLIST = Seed.get_wordlist()
MNEMONIC_24 = ("zoo " * 23 + "vote").split()
MNEMONIC_12 = ("abandon " * 11 + "about").split()
ENTROPY_24 = bytes(range(32))
ENTROPY_12 = bytes(range(16))


def _words(entropy):
    return bip39.mnemonic_from_bytes(entropy).split()


def test_rows_are_word_indices_msb_first():
    rows = mnemonic_to_rows(MNEMONIC_12, WORDLIST)
    assert rows[0] == [0] * 11                      # "abandon" = index 0
    assert rows[11] == [0] * 9 + [1, 1]              # "about" = index 3
    zoo = mnemonic_to_rows(MNEMONIC_24, WORDLIST)[0]
    assert zoo == [1] * 11                           # "zoo" = 2047


@pytest.mark.parametrize("entropy", [ENTROPY_24, ENTROPY_12, bytes(32), b"\xff" * 16])
def test_round_trip_and_checksum(entropy):
    words = _words(entropy)
    rows = mnemonic_to_rows(words, WORDLIST)
    assert len(rows) == len(words) and all(len(r) == 11 for r in rows)
    assert rows_to_mnemonic(rows, WORDLIST) == words
    assert checksum_is_valid(rows)


def test_checksum_rejects_a_flipped_dot():
    rows = mnemonic_to_rows(_words(ENTROPY_24), WORDLIST)
    rows[23][10] ^= 1           # a checksum bit in the last row
    assert not checksum_is_valid(rows)


def test_unsupported_lengths():
    with pytest.raises(DotMapError):
        mnemonic_to_rows(_words(bytes(20)), WORDLIST)   # 15 words
    assert not checksum_is_valid([[0] * 11] * 23)


def test_decode_as_read():
    words = _words(ENTROPY_24)
    result = decode_rows(mnemonic_to_rows(words, WORDLIST), WORDLIST)
    assert result.is_valid and not result.was_upside_down and result.mnemonic == words


@pytest.mark.parametrize("entropy", [ENTROPY_24, ENTROPY_12])
def test_decode_turns_upside_down_grid_around(entropy):
    words = _words(entropy)
    upside_down = rotate_180(mnemonic_to_rows(words, WORDLIST))
    assert not checksum_is_valid(upside_down)
    result = decode_rows(upside_down, WORDLIST)
    assert result.is_valid and result.was_upside_down
    assert result.mnemonic == words


def test_decode_invalid_both_ways():
    rows = mnemonic_to_rows(_words(ENTROPY_24), WORDLIST)
    rows[5][3] ^= 1
    for candidate in (rows, rotate_180(rows)):
        result = decode_rows(candidate, WORDLIST)
        assert not result.is_valid and result.mnemonic is None


def test_tracker_needs_repeated_valid_reads():
    words = _words(ENTROPY_24)
    rows = mnemonic_to_rows(words, WORDLIST)
    t = DotMapScanTracker(WORDLIST, valid_reads=2)
    assert t.add(rows) is None
    assert t.add(None) is None                # grid lost: start again
    assert t.add(rows) is None
    final = t.add(rows)
    assert final.is_valid and final.mnemonic == words


def test_tracker_counts_both_orientations_as_the_same_seed():
    words = _words(ENTROPY_12)
    rows = mnemonic_to_rows(words, WORDLIST)
    t = DotMapScanTracker(WORDLIST, valid_reads=2)
    assert t.add(rows) is None
    final = t.add(rotate_180(rows))           # card turned around between frames
    assert final.mnemonic == words


def test_tracker_reports_invalid_only_after_consistent_reads():
    rows = mnemonic_to_rows(_words(ENTROPY_24), WORDLIST)
    rows[0][0] ^= 1
    good = mnemonic_to_rows(_words(ENTROPY_24), WORDLIST)
    t = DotMapScanTracker(WORDLIST, valid_reads=2, invalid_reads=3)
    assert t.add(rows) is None
    assert t.add(rows) is None
    assert t.add(good) is None                # a different read resets the count
    t2 = DotMapScanTracker(WORDLIST, invalid_reads=3)
    assert t2.add(rows) is None and t2.add(rows) is None
    final = t2.add(rows)
    assert final is not None and not final.is_valid
