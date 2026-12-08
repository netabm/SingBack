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


def test_voiced_runs_separate_a_lead_in_blip_from_the_main_note():
    from singback.pitch_extraction import voiced_runs
    from singback.synth import melody
    y = melody([(220.0, 0.25), (0.0, 0.6), (330.0, 1.0)])
    runs = voiced_runs(extract_pitch(y, DEFAULT_SR))
    assert len(runs) == 2
    (s1, e1, hz1), (s2, e2, hz2) = runs
    assert s1 < 0.1 and e1 < 0.4 and hz1 == pytest.approx(220, rel=0.03)
    assert 0.75 < s2 < 1.0 and hz2 == pytest.approx(330, rel=0.03)


def test_voiced_runs_of_unvoiced_audio_is_empty():
    from singback.pitch_extraction import PitchTrack, voiced_runs
    n = 50
    track = PitchTrack(np.arange(n) * 0.0116, np.full(n, np.nan), np.zeros(n, bool),
                       np.zeros(n), 22050, 256)
    assert voiced_runs(track) == []


def _take_with_rumble():
    from singback.synth import melody
    rumble_a, rumble_b = tone(66.0, 0.34, amplitude=0.25), tone(73.0, 0.2, amplitude=0.25)
    singing = melody([(262.0, 0.5), (330.0, 0.5), (392.0, 0.5)])
    gap = lambda s: np.zeros(int(s * DEFAULT_SR), dtype=np.float32)
    return np.concatenate([rumble_a, gap(0.3), singing, gap(0.3), rumble_b])


def test_low_rumble_before_and_after_singing_is_removed():
    from singback.pitch_extraction import clean_pitch_track, voiced_runs
    raw = extract_pitch(_take_with_rumble(), DEFAULT_SR)
    assert len(voiced_runs(raw)) >= 3                      # rumble shows up as "voiced"
    clean, removed = clean_pitch_track(raw)
    runs = voiced_runs(clean)
    assert removed > 0 and len(runs) == 1
    assert runs[0][0] > 0.55                               # starts at the real singing


def test_cleaning_a_clean_track_changes_nothing():
    from singback.pitch_extraction import clean_pitch_track
    from singback.synth import melody
    raw = extract_pitch(melody([(262.0, 0.5), (330.0, 0.5), (392.0, 0.5)]), DEFAULT_SR)
    clean, removed = clean_pitch_track(raw)
    assert removed == 0
    assert np.array_equal(clean.f0_hz, raw.f0_hz, equal_nan=True)