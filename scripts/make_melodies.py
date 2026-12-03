"""Generate the original practice melodies (all written for this project)."""
from pathlib import Path

from singback.midi_authoring import write_melody_midi

OUT = Path(__file__).resolve().parent.parent / "data" / "reference"


def sequential(pitches_and_lengths):
    """Turn [(pitch, length_beats), ...] into notes placed back to back."""
    beat, notes = 0.0, []
    for pitch, length in pitches_and_lengths:
        if pitch is not None:          # None = rest
            notes.append((pitch, beat, length))
        beat += length
    return notes


MELODIES = {
    # C major scale up and down: the simplest pitch-accuracy exercise
    "major_scale": (80, sequential(
        [(60, 1), (62, 1), (64, 1), (65, 1), (67, 1), (69, 1), (71, 1), (72, 2),
         (71, 1), (69, 1), (67, 1), (65, 1), (64, 1), (62, 1), (60, 2)])),
    # Arpeggio with leaps: practises jumping to a note accurately
    "arpeggio_leaps": (90, sequential(
        [(60, 1), (64, 1), (67, 1), (72, 2), (None, 1),
         (67, 1), (64, 1), (60, 2)])),
    # Short original phrase with repeated notes, steps and one rest
    "original_phrase": (96, sequential(
        [(64, 1), (64, 0.5), (67, 0.5), (69, 1), (67, 1),
         (64, 1), (62, 0.5), (60, 0.5), (62, 2), (None, 1), (60, 2)])),
}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (tempo, notes) in MELODIES.items():
        write_melody_midi(OUT / f"{name}.mid", notes, tempo_bpm=tempo)
        print("wrote", OUT / f"{name}.mid")