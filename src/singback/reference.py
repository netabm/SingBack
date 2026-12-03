"""Reference melodies: MIDI file -> notes -> pitch curve on a frame grid."""
from dataclasses import dataclass

import numpy as np
import pretty_midi
import librosa

from singback.pitch_math import midi_to_hz

MAX_TRIMMABLE_OVERLAP_S = 0.030  # legato overlaps up to 30 ms are cleaned up


class InvalidReferenceError(ValueError):
    """Raised when a MIDI file cannot be used as a singing reference."""


@dataclass(frozen=True)
class ReferenceNote:
    index: int
    midi_note: int
    frequency_hz: float
    start_s: float
    duration_s: float
    velocity: int

    @property
    def end_s(self):
        return self.start_s + self.duration_s


@dataclass(frozen=True)
class ReferenceCurve:
    times_s: np.ndarray     # frame times the curve was sampled at
    f0_hz: np.ndarray       # reference pitch per frame, NaN during rests
    note_index: np.ndarray  # index of the active note per frame, -1 during rests


def load_reference_notes(path):
    """Parse a MIDI file into a time-ordered list of monophonic notes."""
    try:
        midi = pretty_midi.PrettyMIDI(str(path))
    except Exception as exc:  # pretty_midi/mido raise many different types
        raise InvalidReferenceError(f"Cannot parse MIDI file: {exc}") from exc

    raw = [n for inst in midi.instruments if not inst.is_drum for n in inst.notes]
    if not raw:
        raise InvalidReferenceError("MIDI file contains no pitched notes")
    
    raw.sort(key=lambda n: (n.start, n.pitch))

    spans = []  # [pitch, start, end, velocity]
    for n in raw:
        if n.end <= n.start:
            raise InvalidReferenceError("MIDI file contains a note with no duration")
        
        if spans and n.start < spans[-1][2]:
            overlap = spans[-1][2] - n.start
            if overlap > MAX_TRIMMABLE_OVERLAP_S:
                raise InvalidReferenceError(
                    "Reference must be monophonic: notes overlap by "
                    f"{overlap * 1000:.0f} ms at {n.start:.2f} s")
            
            spans[-1][2] = n.start  # trim the previous note
        spans.append([n.pitch, n.start, n.end, n.velocity])

    return [
        ReferenceNote(i, p, float(midi_to_hz(p)), s, e - s, v)
        for i, (p, s, e, v) in enumerate(spans)
    ]


def reference_pitch_curve(notes, times_s):
    """Sample the reference melody at the given frame times."""
    times = np.asarray(times_s, dtype=np.float64)
    starts = np.array([n.start_s for n in notes])
    ends = np.array([n.end_s for n in notes])
    freqs = np.array([n.frequency_hz for n in notes])

    idx = np.searchsorted(starts, times, side="right") - 1
    safe_idx = np.clip(idx, 0, len(notes) - 1)
    active = (idx >= 0) & (times < ends[safe_idx])

    f0 = np.where(active, freqs[safe_idx], np.nan)
    note_index = np.where(active, safe_idx, -1)
    return ReferenceCurve(times_s=times, f0_hz=f0, note_index=note_index)


def reference_curve_on_grid(notes, sr, hop_length):
    """Sample the reference on its own frame grid (same hop as the singer's)."""
    n_frames = int(np.ceil(max(n.end_s for n in notes) * sr / hop_length)) + 1
    times = librosa.frames_to_time(
        np.arange(n_frames), 
        sr=sr, 
        hop_length=hop_length)
    return reference_pitch_curve(notes, times)