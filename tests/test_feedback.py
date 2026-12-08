from dataclasses import replace

import pytest
from helpers import MELODY, make_notes

from singback.feedback import generate_recommendations
from singback.metrics import AnalysisMetrics, NoteResult
from singback.pipeline import analyze_performance
from singback.synth import DEFAULT_SR, render_notes
from singback.transposition import Transposition

# six notes, one per second, so note k spans [k, k + 0.8)
NOTES = make_notes([(60 + i, float(i), 0.8) for i in range(6)])


def note(i, deviation, onset=0.0):
    if deviation is None:
        return NoteResult(i, 60 + i, None, None, None, None, False, None, None)
    return NoteResult(i, 60 + i, 60 + i + deviation / 100, deviation, onset, 0.9,
                      abs(deviation) <= 50, i * 1000, i * 1000 + 800)


def metrics(deviations, onsets=None, **overrides):
    onsets = onsets or [0.0] * len(deviations)
    values = dict(
        algorithm_version="t", pitch_accuracy_percentage=90.0,
        median_pitch_deviation_cents=0.0, timing_accuracy_percentage=100.0,
        voiced_coverage_percentage=100.0, analysis_confidence=0.95,
        confidence_components={"voicing": 0.95, "enough_data": 1.0,
                               "transposition": 1.0, "tracker_stability": 1.0},
        transposition=None,
        notes=[note(i, d, o) for i, (d, o) in enumerate(zip(deviations, onsets))])
    values.update(overrides)
    return AnalysisMetrics(**values)


def kinds(recs):
    return [r.recommendation_type for r in recs]


def test_clean_performance_gets_only_praise():
    recs = generate_recommendations(metrics([0, 5, -10, 8, 0, 3]), NOTES)
    assert kinds(recs) == ["praise"]


def test_last_two_notes_flat_gives_one_targeted_recommendation():
    recs = generate_recommendations(metrics([0, 0, 0, 0, -80, -90]), NOTES)
    assert kinds(recs) == ["pitch"]
    rec = recs[0]
    assert "Notes 5\u20136" in rec.message and "flat" in rec.message
    assert "at the end" in rec.message
    assert (rec.start_time_ms, rec.end_time_ms) == (4000, 5800)


def test_consistent_bias_replaces_per_note_messages():
    recs = generate_recommendations(metrics([-70, -60, -80, -65, -70, 0]), NOTES)
    assert kinds(recs) == ["consistent_bias"]
    assert "flat" in recs[0].message and "70 cents" in recs[0].message


def test_opposite_directions_are_not_merged():
    recs = generate_recommendations(metrics([0, 0, 90, -90, 0, 0]), NOTES)
    assert kinds(recs) == ["pitch", "pitch"]
    assert "sharp" in recs[0].message and "flat" in recs[1].message


def test_missed_note_is_reported_with_its_name():
    recs = generate_recommendations(metrics([0, 0, None, 0, 0, 0]), NOTES)
    assert recs[0].recommendation_type == "missed_note"
    assert "Note 3 (D4)" in recs[0].message
    assert "pitch" not in kinds(recs)


def test_single_late_note_is_called_out():
    recs = generate_recommendations(metrics([0] * 6, onsets=[0, 0, 300, 0, 0, 0]), NOTES)
    assert kinds(recs) == ["timing"]
    assert "late" in recs[0].message and "Note 3" in recs[0].message


def test_many_timing_problems_give_one_general_message():
    recs = generate_recommendations(
        metrics([0] * 6, onsets=[0, 300, -350, 450, 0, 0]), NOTES)
    assert kinds(recs) == ["timing"]
    assert "tapping" in recs[0].message and recs[0].start_time_ms == 0


def test_low_confidence_explains_the_weakest_component_and_comes_first():
    comps = {"voicing": 0.9, "enough_data": 1.0, "transposition": 1.0,
             "tracker_stability": 0.2}
    recs = generate_recommendations(
        metrics([-80, 0, 0, 0, 0, 0], analysis_confidence=0.2, confidence_components=comps),
        NOTES)
    assert recs[0].recommendation_type == "analysis_quality"
    assert "headphones" in recs[0].message
    assert "praise" not in kinds(recs)


def test_octave_difference_is_explained_not_punished():
    t = Transposition(0, -1, -12.0, False)
    recs = generate_recommendations(metrics([0] * 6, transposition=t), NOTES)
    assert "info" in kinds(recs) and "praise" in kinds(recs)
    assert "lower" in [r for r in recs if r.recommendation_type == "info"][0].message


def test_low_coverage_without_missed_notes_gives_voicing_advice():
    recs = generate_recommendations(
        metrics([0] * 6, voiced_coverage_percentage=70.0), NOTES)
    assert "low_voicing" in kinds(recs)


def test_output_is_sorted_by_priority_and_deterministic():
    m = metrics([None, 0, 0, 0, -90, -90], onsets=[0, 0, 0, 0, 0, 0])
    first, second = generate_recommendations(m, NOTES), generate_recommendations(m, NOTES)
    assert first == second
    assert [r.priority for r in first] == sorted(r.priority for r in first)


def test_end_to_end_flat_ending_is_found_in_synthetic_audio():
    ref = make_notes(MELODY)
    singer = [replace(n, frequency_hz=n.frequency_hz * 2 ** (-80 / 1200)) if i >= 3 else n
              for i, n in enumerate(ref)]
    analysis = analyze_performance(render_notes(singer), DEFAULT_SR, ref)
    pitch_recs = [r for r in analysis.recommendations if r.recommendation_type == "pitch"]
    assert len(pitch_recs) == 1
    assert "flat" in pitch_recs[0].message
    assert pitch_recs[0].start_time_ms == round(ref[3].start_s * 1000)
    assert pitch_recs[0].end_time_ms == round(ref[4].end_s * 1000)


def test_key_mismatch_gets_one_message_and_no_note_by_note_noise():
    t = Transposition(0, 0, -5.0, True, key_offset_semitones=-5)
    m = metrics([-500, -480, None, None, -520, -490], transposition=t,
                analysis_confidence=0.5)
    recs = generate_recommendations(m, NOTES)
    assert kinds(recs) == ["key_suggestion"]
    assert "5 semitones lower" in recs[0].message and "-5" in recs[0].message


def test_key_suggestion_adds_to_the_users_current_choice():
    t = Transposition(user_semitones=2, octave_shift=0, offset_semitones=3.0,
                      is_ambiguous=False, key_offset_semitones=3)
    assert t.suggested_user_semitones == 5
    assert Transposition(0, 0, 0.2, False).suggested_user_semitones is None


def test_feedback_trusts_the_accuracy_verdict_from_the_metrics():
    results = [note(i, 0) for i in range(6)]
    results[2] = replace(results[2], pitch_deviation_cents=52.0, is_accurate=True)
    recs = generate_recommendations(metrics([0] * 6, notes=results), NOTES)
    assert kinds(recs) == ["praise"]