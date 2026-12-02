import numpy as np
import pytest

from singback.pitch_extraction import AudioValidationError, extract_pitch
from singback.pitch_math import cents_between
from singback.synth import DEFAULT_SR, melody, tone


@pytest.mark.parametrize("freq", [110.0, 220.0, 440.0, 880.0])
@pytest.mark.parametrize("harmonics", [(1.0,), (1.0, 0.5, 0.33, 0.25)])
def test_recovers_known_pitch(freq, harmonics):
    y = tone(freq, 1.0, harmonics=harmonics)
    track = extract_pitch(y, DEFAULT_SR)
    voiced = track.f0_hz[~np.isnan(track.f0_hz)]
    assert len(voiced) > 0.7 * len(track.f0_hz)
    assert abs(cents_between(np.median(voiced), freq)) < 10

def test_melody_steps_are_detected_in_order():
    notes = [(440.0, 1.0), (523.25, 1.0), (659.25, 1.0)]  # A4, C5, E5
    track = extract_pitch(melody(notes), DEFAULT_SR)
    for i, (freq, _) in enumerate(notes):
        mid = (track.times_s > i + 0.3) & (track.times_s < i + 0.7)
        segment = track.f0_hz[mid]
        segment = segment[~np.isnan(segment)]
        assert abs(cents_between(np.median(segment), freq)) < 10

def test_silent_gap_is_unvoiced():
    y = melody([(440.0, 1.0), (0.0, 1.0), (440.0, 1.0)])
    track = extract_pitch(y, DEFAULT_SR)
    gap = (track.times_s > 1.2) & (track.times_s < 1.8)
    assert np.all(np.isnan(track.f0_hz[gap]))

def test_other_sample_rates_are_resampled():
    y = tone(440.0, 1.0, sr=44100)
    track = extract_pitch(y, 44100)
    voiced = track.f0_hz[~np.isnan(track.f0_hz)]
    assert abs(cents_between(np.median(voiced), 440.0)) < 10

@pytest.mark.parametrize("bad", [np.array([]), np.zeros(22050), np.zeros(100) + 0.5])
def test_invalid_audio_raises(bad):
    with pytest.raises(AudioValidationError):
        extract_pitch(bad, DEFAULT_SR)