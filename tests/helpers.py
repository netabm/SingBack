from singback.reference import ReferenceNote
from singback.pitch_math import midi_to_hz


def make_notes(spec):
    """spec: [(midi_pitch, start_s, duration_s), ...] -> list of ReferenceNote."""
    return [ReferenceNote(i, p, float(midi_to_hz(p)), s, d, 90)
            for i, (p, s, d) in enumerate(spec)]


MELODY = [(60, 0.0, 0.6), (64, 0.7, 0.6), (67, 1.4, 0.6), (64, 2.1, 0.6), (60, 2.8, 0.6)]