from dataclasses import replace

import numpy as np
import pytest
from helpers import MELODY, make_notes

from singback.alignment import align_to_reference
from singback.pitch_extraction import (HOP_LENGTH, TARGET_SR,
                                       AudioValidationError, extract_pitch)
from singback.pitch_math import cents_between
from singback.reference import reference_curve_on_grid
from singback.synth import DEFAULT_SR, render_notes
from singback.transposition import resolve_transposition


def run(notes, singer_notes, cents=0.0):
    """Sing singer_notes, align the result against the reference notes."""
    audio = render_notes(singer_notes, detune_cents=cents)
    track = extract_pitch(audio, DEFAULT_SR)
    ref = reference_curve_on_grid(notes, TARGET_SR, HOP_LENGTH)
    return track, ref, align_to_reference(track.f0_hz, ref.f0_hz)


def assert_notes_matched(track, ref, alignment, singer_notes, min_fraction=0.95):
    """Frames in the middle of each sung note must map into the same reference note."""
    for k, n in enumerate(singer_notes):
        mid = (track.times_s > n.start_s + 0.15) & (track.times_s < n.end_s - 0.15)
        matched = ref.note_index[alignment.ref_frame[mid]]
        assert np.mean(matched == k) >= min_fraction, f"note {k} misaligned"


def test_identical_performance_aligns_note_for_note():
    notes = make_notes(MELODY)
    track, ref, al = run(notes, notes)
    assert_notes_matched(track, ref, al, notes)
    assert al.mean_cost < 0.5


def test_late_start_is_absorbed():
    notes = make_notes(MELODY)
    late = [replace(n, start_s=n.start_s + 1.0) for n in notes]
    track, ref, al = run(notes, late)
    assert_notes_matched(track, ref, al, late)
    assert np.all(al.ref_frame[track.times_s < 0.9] == -1)  # leading silence unmatched


def test_slower_tempo_is_absorbed():
    notes = make_notes(MELODY)
    slow = [replace(n, start_s=n.start_s * 1.25, duration_s=n.duration_s * 1.25)
            for n in notes]
    track, ref, al = run(notes, slow)
    assert_notes_matched(track, ref, al, slow)


def test_faster_tempo_is_absorbed():
    notes = make_notes(MELODY)
    fast = [replace(n, start_s=n.start_s * 0.8, duration_s=n.duration_s * 0.8)
            for n in notes]
    track, ref, al = run(notes, fast)
    assert_notes_matched(track, ref, al, fast)


def test_one_wrong_note_does_not_derail_the_others():
    notes = make_notes(MELODY)
    wrong = list(notes)
    wrong[2] = replace(notes[2], frequency_hz=notes[2].frequency_hz * 2 ** (3 / 12))
    track, ref, al = run(notes, wrong)
    for k in (0, 1, 3, 4):
        mid = (track.times_s > notes[k].start_s + 0.15) & (track.times_s < notes[k].end_s - 0.15)
        assert np.mean(ref.note_index[al.ref_frame[mid]] == k) >= 0.95


def test_alignment_is_monotonic():
    notes = make_notes(MELODY)
    slow = [replace(n, start_s=n.start_s * 1.3 + 0.5, duration_s=n.duration_s * 1.3)
            for n in notes]
    track, ref, al = run(notes, slow)
    matched = al.ref_frame[al.ref_frame >= 0]
    assert np.all(np.diff(matched) >= 0)


def test_full_chain_octave_lower_sharp_and_late():
    """Singer is an octave low, 30 cents sharp and 0.8 s late: still measured as +30."""
    notes = make_notes(MELODY)
    late = [replace(n, start_s=n.start_s + 0.8) for n in notes]
    audio = render_notes(late, detune_cents=-1200 + 30)
    track = extract_pitch(audio, DEFAULT_SR)

    shifted, info = resolve_transposition(notes, track.f0_hz)
    assert info.octave_shift == -1
    ref = reference_curve_on_grid(shifted, TARGET_SR, HOP_LENGTH)
    al = align_to_reference(track.f0_hz, ref.f0_hz)

    inside = np.zeros(len(track.times_s), dtype=bool)
    for n in late:
        inside |= (track.times_s > n.start_s + 0.15) & (track.times_s < n.end_s - 0.15)
    dev = cents_between(track.f0_hz[inside], ref.f0_hz[al.ref_frame[inside]])
    assert np.isfinite(dev).all()
    assert np.median(dev) == pytest.approx(30.0, abs=10)


def test_silent_singer_raises():
    notes = make_notes(MELODY)
    ref = reference_curve_on_grid(notes, TARGET_SR, HOP_LENGTH)
    with pytest.raises(AudioValidationError):
        align_to_reference(np.full(300, np.nan), ref.f0_hz)



def test_flat_notes_near_a_neighbouring_pitch_stay_with_their_own_note():
    """Regression: a legato scale where two notes are 70 cents flat.

    A flat F is only 30 cents from the E below it. Without a penalty on
    stretching the path, DTW slid frames of the flat note onto its neighbour.
    """
    scale = make_notes([(60 + i, i * 0.6, 0.6) for i in range(8)])   # no gaps
    singer = [replace(n, frequency_hz=n.frequency_hz * 2 ** (-70 / 1200)) if i in (4, 5) else n
              for i, n in enumerate(scale)]
    audio = render_notes(
        [replace(n, start_s=n.start_s * 1.1 + 0.8, duration_s=n.duration_s * 1.1) for n in singer],
        harmonics=(1.0, 0.5, 0.33, 0.25))
    track = extract_pitch(audio, DEFAULT_SR)
    ref = reference_curve_on_grid(scale, TARGET_SR, HOP_LENGTH)
    al = align_to_reference(track.f0_hz, ref.f0_hz)
    for k, n in enumerate(scale):
        start, dur = n.start_s * 1.1 + 0.8, n.duration_s * 1.1
        mid = (track.times_s > start + 0.15) & (track.times_s < start + dur - 0.15)
        assert np.mean(ref.note_index[al.ref_frame[mid]] == k) >= 0.9, f"note {k}"