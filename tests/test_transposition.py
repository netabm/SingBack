import numpy as np
import pytest
from helpers import MELODY, make_notes

from singback.pitch_extraction import AudioValidationError, extract_pitch
from singback.synth import DEFAULT_SR, render_notes
from singback.transposition import resolve_transposition, shift_notes


def sing(notes, cents):
    return extract_pitch(
        render_notes(notes, detune_cents=cents), 
        DEFAULT_SR
        ).f0_hz


@pytest.mark.parametrize("octaves", [-1, 0, 1])
def test_whole_octave_shifts_are_detected(octaves):
    notes = make_notes(MELODY)
    _, info = resolve_transposition(notes, sing(notes, 1200 * octaves))
    assert info.octave_shift == octaves
    assert not info.is_ambiguous


def test_small_detune_is_not_mistaken_for_octave_shift():
    notes = make_notes(MELODY)
    _, info = resolve_transposition(notes, sing(notes, 40))
    assert info.octave_shift == 0


def test_user_selected_transposition_is_applied_before_octave_detection():
    notes = make_notes(MELODY)
    # singer performs the melody 3 semitones up AND one octave up
    f0 = sing(notes, 300 + 1200)
    shifted, info = resolve_transposition(notes, f0, user_semitones=3)
    assert info.octave_shift == 1
    assert info.total_semitones == 15
    assert shifted[0].midi_note == 60 + 15


def test_auto_octave_can_be_disabled():
    notes = make_notes(MELODY)
    shifted, info = resolve_transposition(notes, sing(notes, -1200), auto_octave=False)
    assert info.octave_shift == 0
    assert shifted[0].midi_note == 60
    assert info.offset_semitones == pytest.approx(-12, abs=0.3)


def test_half_octave_offset_is_flagged_ambiguous():
    notes = make_notes(MELODY)
    _, info = resolve_transposition(notes, sing(notes, 600))
    assert info.is_ambiguous


def test_too_little_singing_raises():
    notes = make_notes(MELODY)
    f0 = np.full(200, np.nan)
    f0[:5] = 440.0
    with pytest.raises(AudioValidationError):
        resolve_transposition(notes, f0)


def test_shift_notes_does_not_mutate_input():
    notes = make_notes(MELODY)
    shifted = shift_notes(notes, 12)
    assert notes[0].midi_note == 60
    assert shifted[0].frequency_hz == pytest.approx(2 * notes[0].frequency_hz)



@pytest.mark.parametrize("semitones", [-7, -5, -3, 2, 4])
def test_other_keys_are_suggested_not_silently_applied(semitones):
    notes = make_notes(MELODY)
    shifted, info = resolve_transposition(notes, sing(notes, 100 * semitones))
    assert info.suggested_user_semitones is not None
    # following the suggestion must make the performance fit
    again, info2 = resolve_transposition(notes, sing(notes, 100 * semitones),
                                         user_semitones=info.suggested_user_semitones)
    assert info2.suggested_user_semitones is None
    assert shifted[0].midi_note == 60 + 12 * info.octave_shift   # nothing applied silently


def test_small_offsets_are_not_treated_as_a_different_key():
    notes = make_notes(MELODY)
    _, info = resolve_transposition(notes, sing(notes, 90))     # 90 cents sharp
    assert info.suggested_user_semitones is None


def test_manual_octave_mode_still_reports_the_octave_as_a_key_offset():
    notes = make_notes(MELODY)
    _, info = resolve_transposition(notes, sing(notes, -1200), auto_octave=False)
    assert info.suggested_user_semitones == -12