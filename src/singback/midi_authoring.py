"""Helpers for writing the original reference melodies as MIDI files."""
import pretty_midi


def write_melody_midi(path, notes, tempo_bpm=100.0, program=0):
    """notes: iterable of (midi_pitch, start_beat, length_beats)."""
    sec_per_beat = 60.0 / tempo_bpm
    midi = pretty_midi.PrettyMIDI(initial_tempo=tempo_bpm)
    inst = pretty_midi.Instrument(program=program)
    
    for pitch, start_beat, length_beats in notes:
        inst.notes.append(pretty_midi.Note(
            velocity=90, pitch=int(pitch),
            start=start_beat * sec_per_beat,
            end=(start_beat + length_beats) * sec_per_beat))
    midi.instruments.append(inst)
    midi.write(str(path))