import numpy as np
import pretty_midi
import pytest

from singback.midi_authoring import write_melody_midi
from singback.pitch_extraction import extract_pitch
from singback.pitch_math import cents_between
from singback.reference import (InvalidReferenceError, load_reference_notes,
                                reference_pitch_curve)
from singback.synth import DEFAULT_SR, render_notes


def make_midi(tmp_path, notes, tempo=120.0, name="m.mid"):
    path = tmp_path / name
    write_melody_midi(path, notes, tempo_bpm=tempo)
    return path


def test_notes_are_parsed_in_time_order(tmp_path):
    path = make_midi(tmp_path, [(64, 1, 1), (60, 0, 1), (67, 2, 1)])
    notes = load_reference_notes(path)
    assert [n.midi_note for n in notes] == [60, 64, 67]
    assert [n.index for n in notes] == [0, 1, 2]
    assert notes[0].frequency_hz == pytest.approx(261.63, abs=0.01)


def test_tempo_converts_beats_to_seconds(tmp_path):
    fast = load_reference_notes(make_midi(tmp_path, [(60, 1, 1)], tempo=120, name="a.mid"))
    slow = load_reference_notes(make_midi(tmp_path, [(60, 1, 1)], tempo=60, name="b.mid"))
    assert fast[0].start_s == pytest.approx(0.5, abs=0.01)   # 1 beat at 120 bpm
    assert slow[0].start_s == pytest.approx(1.0, abs=0.01)   # 1 beat at 60 bpm
    assert slow[0].duration_s == pytest.approx(2 * fast[0].duration_s, rel=0.02)


def test_drum_tracks_are_ignored(tmp_path):
    midi = pretty_midi.PrettyMIDI()
    drums = pretty_midi.Instrument(program=0, is_drum=True)
    drums.notes.append(pretty_midi.Note(100, 36, 0.0, 0.5))
    voice = pretty_midi.Instrument(program=0)
    voice.notes.append(pretty_midi.Note(100, 60, 0.0, 0.5))
    midi.instruments += [drums, voice]
    path = tmp_path / "d.mid"
    midi.write(str(path))
    assert [n.midi_note for n in load_reference_notes(path)] == [60]


def test_tiny_overlap_is_trimmed(tmp_path):
    midi = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0)
    inst.notes += [pretty_midi.Note(90, 60, 0.0, 0.51), pretty_midi.Note(90, 62, 0.5, 1.0)]
    midi.instruments.append(inst)
    path = tmp_path / "o.mid"
    midi.write(str(path))
    notes = load_reference_notes(path)
    assert notes[0].end_s <= notes[1].start_s + 1e-9


def test_chords_are_rejected(tmp_path):
    path = make_midi(tmp_path, [(60, 0, 2), (64, 0, 2)])
    with pytest.raises(InvalidReferenceError, match="monophonic"):
        load_reference_notes(path)


def test_empty_and_corrupt_files_are_rejected(tmp_path):
    empty = tmp_path / "e.mid"
    pretty_midi.PrettyMIDI().write(str(empty))
    with pytest.raises(InvalidReferenceError):
        load_reference_notes(empty)
    garbage = tmp_path / "g.mid"
    garbage.write_bytes(b"not a midi file")
    with pytest.raises(InvalidReferenceError):
        load_reference_notes(garbage)


def test_curve_values_and_rests(tmp_path):
    # A4 for 1 s, rest for 1 s, C5 for 1 s (tempo 60 -> 1 beat = 1 s)
    notes = load_reference_notes(make_midi(tmp_path, [(69, 0, 1), (72, 2, 1)], tempo=60))
    times = np.array([-0.1, 0.0, 0.5, 0.999, 1.0, 1.5, 2.0, 2.9, 3.0, 5.0])
    curve = reference_pitch_curve(notes, times)
    assert curve.note_index.tolist() == [-1, 0, 0, 0, -1, -1, 1, 1, -1, -1]
    assert curve.f0_hz[1] == pytest.approx(440.0)
    assert curve.f0_hz[6] == pytest.approx(523.25, abs=0.01)
    assert np.isnan(curve.f0_hz[[0, 4, 5, 8, 9]]).all()


def test_synthetic_singer_matches_reference_curve(tmp_path):
    """End to end: render the reference, detune it +30 cents, detect, compare."""
    notes = load_reference_notes(make_midi(
        tmp_path, [(60, 0, 1), (64, 1, 1), (67, 2, 1)], tempo=60))
    audio = render_notes(notes, detune_cents=30.0)
    track = extract_pitch(audio, DEFAULT_SR)
    curve = reference_pitch_curve(notes, track.times_s)

    # judge only frames well inside notes (transitions are ambiguous)
    inside = np.zeros_like(track.times_s, dtype=bool)
    for n in notes:
        inside |= (track.times_s > n.start_s + 0.2) & (track.times_s < n.end_s - 0.2)
    deviation = cents_between(track.f0_hz[inside], curve.f0_hz[inside])
    assert np.isfinite(deviation).all()
    assert np.median(deviation) == pytest.approx(30.0, abs=10)