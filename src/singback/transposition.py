"""Handling singers who sing the right melody in a different octave or key."""
from dataclasses import dataclass, replace

import numpy as np

from singback.pitch_extraction import AudioValidationError
from singback.pitch_math import hz_to_midi, midi_to_hz

MIN_VOICED_FRAMES = 20        # ~0.23 s of detected singing
AMBIGUITY_SEMITONES = 4.0     # residual beyond this = octave guess is unreliable
KEY_SUGGESTION_SEMITONES = 1.5  # whole performance this far off = probably another key


@dataclass(frozen=True)
class Transposition:
    user_semitones: int       # chosen by the singer (key / register)
    octave_shift: int         # detected automatically, in whole octaves
    offset_semitones: float   # singer median minus reference median, before octave fix
    is_ambiguous: bool
    key_offset_semitones: int = 0   # leftover whole-performance offset (0 = none worth fixing)

    @property
    def total_semitones(self):
        return self.user_semitones + 12 * self.octave_shift

    @property
    def suggested_user_semitones(self):
        """Transposition to try next time, or None if the current one fits."""
        if self.key_offset_semitones == 0:
            return None
        return self.user_semitones + self.key_offset_semitones


def shift_notes(notes, semitones):
    """Return copies of the notes transposed by a whole number of semitones."""
    return [
        replace(n, midi_note=n.midi_note + semitones,
                frequency_hz=float(midi_to_hz(n.midi_note + semitones)))
        for n in notes
    ]


def _weighted_median(values, weights):
    order = np.argsort(values)
    values = np.asarray(values, dtype=float)[order]
    cum = np.cumsum(np.asarray(weights, dtype=float)[order])
    return float(values[np.searchsorted(cum, cum[-1] / 2.0)])


def resolve_transposition(notes, singer_f0_hz, user_semitones=0, auto_octave=True):
    """Return (reference notes to compare against, Transposition used)."""
    shifted = shift_notes(notes, user_semitones)

    singer_midi = hz_to_midi(singer_f0_hz)
    singer_midi = singer_midi[np.isfinite(singer_midi)]
    
    if singer_midi.size < MIN_VOICED_FRAMES:
        raise AudioValidationError("Not enough singing detected to analyse")

    singer_median = float(np.median(singer_midi))
    ref_median = _weighted_median([n.midi_note for n in shifted],
                                  [n.duration_s for n in shifted])
    offset = singer_median - ref_median
    nearest_octave = int(np.round(offset / 12.0))
    residual = offset - 12.0 * nearest_octave

    octave_shift = nearest_octave if auto_octave else 0
    final_notes = shift_notes(shifted, 12 * octave_shift)
    
    leftover = offset - 12.0 * octave_shift     # what is still wrong after what we applied
    key_offset = int(np.round(leftover)) if abs(leftover) >= KEY_SUGGESTION_SEMITONES else 0
    
    info = Transposition(user_semitones, octave_shift, offset,
                         is_ambiguous=abs(residual) > AMBIGUITY_SEMITONES,
                         key_offset_semitones=key_offset)
    return final_notes, info