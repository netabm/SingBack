import numpy as np
import pytest

from singback.pitch_math import cents_between, hz_to_midi, midi_to_hz


def test_a4_is_midi_69():
    assert hz_to_midi(440.0) == pytest.approx(69.0)

def test_octave_up_is_twelve_semitones():
    assert hz_to_midi(880.0) - hz_to_midi(440.0) == pytest.approx(12.0)

def test_round_trip():
    freqs = np.array([82.41, 261.63, 440.0, 987.77])
    assert midi_to_hz(hz_to_midi(freqs)) == pytest.approx(freqs)

def test_one_semitone_is_100_cents():
    assert cents_between(440 * 2 ** (1 / 12), 440.0) == pytest.approx(100.0)

def test_flat_note_is_negative_cents():
    assert cents_between(430.0, 440.0) < 0

@pytest.mark.parametrize("bad", [0.0, -10.0, np.nan])
def test_invalid_frequencies_give_nan(bad):
    assert np.isnan(hz_to_midi(bad))
    assert np.isnan(cents_between(bad, 440.0))
    assert np.isnan(cents_between(440.0, bad))

def test_arrays_are_handled_elementwise():
    result = cents_between(np.array([440.0, np.nan]), 440.0)
    assert result[0] == pytest.approx(0.0)
    assert np.isnan(result[1])


def test_note_names():
    from singback.pitch_math import midi_to_note_name
    assert midi_to_note_name(60) == "C4"
    assert midi_to_note_name(69) == "A4"
    assert midi_to_note_name(61) == "C#4"
    assert midi_to_note_name(59) == "B3"
    assert midi_to_note_name(60.2) == "C4"