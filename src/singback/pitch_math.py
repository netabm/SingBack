"""Conversions between Hz, MIDI note numbers and cents."""
import numpy as np

A4_HZ = 440.0
A4_MIDI = 69
SEMITONES_PER_OCTAVE = 12
CENTS_PER_OCTAVE = 1200.0
_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def hz_to_midi(freq_hz):
    freq = np.asarray(freq_hz, dtype=np.float64)
    safe = np.where(freq > 0, freq, np.nan)
    return A4_MIDI + SEMITONES_PER_OCTAVE * np.log2(safe / A4_HZ)


def midi_to_hz(midi_note):
    midi = np.asarray(midi_note, dtype=np.float64)
    return A4_HZ * 2.0 ** ((midi - A4_MIDI) / SEMITONES_PER_OCTAVE)


def cents_between(freq_detected_hz, freq_reference_hz):
    detected = np.asarray(freq_detected_hz, dtype=np.float64)
    reference = np.asarray(freq_reference_hz, dtype=np.float64)

    valid = (detected > 0) & (reference > 0)

    ratio = np.where(
        valid, 
        detected / np.where(valid, reference, 1.0), 
        np.nan)
    
    return CENTS_PER_OCTAVE * np.log2(ratio)


def midi_to_note_name(midi_note):
    """60 -> 'C4', 69 -> 'A4' (scientific pitch notation, sharps only)."""
    n = int(round(midi_note))
    return f"{_NOTE_NAMES[n % 12]}{n // 12 - 1}"