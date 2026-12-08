from dataclasses import replace

import numpy as np
import pytest
from helpers import MELODY, make_notes

from singback.pipeline import analyze_performance
from singback.synth import DEFAULT_SR, render_notes, tone

NOTES = make_notes(MELODY)


def analyze(singer_notes, cents=0.0, **kwargs):
    audio = render_notes(singer_notes, detune_cents=cents)
    return analyze_performance(audio, DEFAULT_SR, NOTES, **kwargs).metrics


def test_perfect_performance():
    m = analyze(NOTES)
    assert m.pitch_accuracy_percentage >= 99
    assert abs(m.median_pitch_deviation_cents) < 10
    assert m.timing_accuracy_percentage == 100
    assert m.voiced_coverage_percentage >= 95
    assert m.analysis_confidence >= 0.8
    assert all(n.is_accurate for n in m.notes)
    assert m.algorithm_version


def test_slightly_sharp_singer_is_within_tolerance_but_deviation_is_reported():
    m = analyze(NOTES, cents=30)
    assert m.pitch_accuracy_percentage >= 99
    assert m.median_pitch_deviation_cents == pytest.approx(30, abs=10)


def test_clearly_sharp_singer_fails_every_note():
    m = analyze(NOTES, cents=80)
    assert m.pitch_accuracy_percentage <= 5
    assert m.median_pitch_deviation_cents == pytest.approx(80, abs=10)
    assert not any(n.is_accurate for n in m.notes)


def test_flat_singer_has_negative_deviation():
    assert analyze(NOTES, cents=-80).median_pitch_deviation_cents < -60


def test_one_wrong_note_is_isolated():
    wrong = list(NOTES)
    wrong[2] = replace(NOTES[2], frequency_hz=NOTES[2].frequency_hz * 2 ** (3 / 12))
    m = analyze(wrong)
    assert [n.is_accurate for n in m.notes] == [True, True, False, True, True]
    assert m.notes[2].pitch_deviation_cents == pytest.approx(300, abs=20)
    assert 70 <= m.pitch_accuracy_percentage <= 90


def test_skipped_note_lowers_coverage_not_pitch_accuracy():
    skipped = [n for i, n in enumerate(NOTES) if i != 2]
    m = analyze(skipped)
    assert m.notes[2].pitch_deviation_cents is None
    assert not m.notes[2].is_accurate
    assert 70 <= m.voiced_coverage_percentage <= 90
    assert m.pitch_accuracy_percentage >= 99   # accuracy only judges what was sung


def test_late_and_slow_singer_is_not_penalised_for_timing():
    slow_late = [replace(n, start_s=n.start_s * 1.25 + 0.9, duration_s=n.duration_s * 1.25)
                 for n in NOTES]
    m = analyze(slow_late)
    assert m.timing_accuracy_percentage == 100
    assert m.pitch_accuracy_percentage >= 99


def test_one_late_onset_is_detected():
    sloppy = list(NOTES)
    sloppy[3] = replace(NOTES[3], start_s=NOTES[3].start_s + 0.3,
                        duration_s=NOTES[3].duration_s - 0.3)
    m = analyze(sloppy)
    assert m.notes[3].onset_deviation_ms == pytest.approx(300, abs=80)
    assert m.timing_accuracy_percentage <= 85


def test_short_glide_into_a_note_is_forgiven():
    song = []
    for i, n in enumerate(NOTES):
        if i == 1:   # first 80 ms of the note is sung 3 semitones low
            song.append(replace(n, duration_s=0.08, frequency_hz=n.frequency_hz * 2 ** (-3 / 12)))
            song.append(replace(n, start_s=n.start_s + 0.08, duration_s=n.duration_s - 0.08))
        else:
            song.append(n)
    m = analyze(song)
    assert all(n.is_accurate for n in m.notes)
    assert m.pitch_accuracy_percentage >= 95


def test_octave_lower_singer_is_not_penalised():
    m = analyze(NOTES, cents=-1200)
    assert m.transposition.octave_shift == -1
    assert m.pitch_accuracy_percentage >= 99


def test_ambiguous_transposition_lowers_confidence():
    m = analyze(NOTES, cents=600)
    assert m.transposition.is_ambiguous
    assert m.analysis_confidence <= 0.5


def test_very_short_recording_has_low_confidence_and_no_timing():
    short = make_notes([(60, 0.0, 0.45), (64, 0.55, 0.45)])
    audio = render_notes(short)
    m = analyze_performance(audio, DEFAULT_SR, make_notes([(60, 0.0, 0.45), (64, 0.55, 0.45)])).metrics
    assert m.timing_accuracy_percentage is None
    assert m.analysis_confidence <= 0.7


def test_confidence_reports_its_components():
    m = analyze(NOTES)
    assert set(m.confidence_components) == {
        "voicing", "enough_data", "transposition", "tracker_stability"}
    assert m.analysis_confidence == min(m.confidence_components.values())


def test_singing_in_another_key_is_detected_and_the_suggestion_fixes_it():
    first = analyze_performance(render_notes(NOTES, detune_cents=-500), DEFAULT_SR, NOTES)
    assert [r.recommendation_type for r in first.recommendations] == ["key_suggestion"]
    suggestion = first.metrics.transposition.suggested_user_semitones
    assert suggestion == -5

    again = analyze_performance(render_notes(NOTES, detune_cents=-500), DEFAULT_SR, NOTES,
                                user_semitones=suggestion)
    assert again.metrics.pitch_accuracy_percentage >= 99
    assert [r.recommendation_type for r in again.recommendations] == ["praise"]


def test_onset_time_is_reported_for_heard_notes():
    m = analyze(NOTES)
    for note, result in zip(NOTES, m.notes):
        assert result.onset_ms == pytest.approx(note.start_s * 1000, abs=100)


def test_rumble_before_and_after_the_take_does_not_distort_the_timing():
    rumble = lambda hz, d: tone(hz, d, amplitude=0.25)
    gap = lambda sec: np.zeros(int(sec * DEFAULT_SR), dtype=np.float32)
    audio = np.concatenate([rumble(66.0, 0.34), gap(0.4), render_notes(NOTES), gap(0.3),
                            rumble(73.0, 0.2)])
    result = analyze_performance(audio, DEFAULT_SR, NOTES)
    assert result.removed_noise_frames > 0
    assert result.metrics.timing_accuracy_percentage == 100
    assert abs(result.metrics.notes[0].onset_deviation_ms) < 100
    assert result.metrics.notes[0].onset_ms > 700          # first real note, not the rumble


def test_timing_errors_are_centred_on_zero_for_a_real_recording():
    """Regression from a real take: scipy's intercept made 14 of 15 notes look early."""
    from singback.metrics import timing_deviations
    starts = [0, 0.75, 1.5, 2.25, 3, 3.75, 4.5, 5.25, 6.75, 7.5, 8.25, 9, 9.75, 10.5, 11.25]
    sung = [0.70, 1.36, 2.07, 2.71, 3.38, 4.03, 4.74, 5.45, 6.56, 7.27, 7.93, 8.59,
            9.20, 9.81, 10.46]
    deviations = np.asarray(timing_deviations(starts, sung))
    assert abs(np.median(deviations)) < 0.02
    assert np.max(np.abs(deviations)) < 0.16
    assert np.sum(deviations > 0) >= 4 and np.sum(deviations < 0) >= 4