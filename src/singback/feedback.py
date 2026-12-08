"""Deterministic, rule-based practice recommendations.

Every message is produced by a rule that looks at measured values, so each
recommendation can be explained and tested. No language model is involved.
"""
from dataclasses import dataclass

import numpy as np

from singback.metrics import PITCH_TOLERANCE_CENTS, TIMING_TOLERANCE_S, AnalysisMetrics
from singback.pitch_math import midi_to_note_name

BIAS_NOTE_FRACTION = 0.6        # this share of heard notes off in one direction = bias
LOW_CONFIDENCE = 0.6
LOW_COVERAGE_PERCENT = 85.0
MANY_TIMING_NOTES = 3           # this many off-beat notes = general timing advice

PRIORITY = {"key_suggestion": 1, "analysis_quality": 1, "missed_note": 2, "consistent_bias": 3, "pitch": 3,
            "timing": 4, "low_voicing": 5, "info": 8, "praise": 9}

QUALITY_ADVICE = {
    "voicing": "The pitch tracker was unsure about parts of your voice. Try a quieter "
               "room, sing a little louder, and keep the microphone at a steady distance.",
    "enough_data": "Very little singing could be compared with the melody. Try singing "
                   "the whole section.",
    "transposition": "We could not tell which octave or key you were singing in. Pick a "
                     "comfortable key with the transposition control and record again.",
    "tracker_stability": "The pitch tracker jumped around a lot, often because of "
                         "background noise or the reference leaking into the microphone. "
                         "Use headphones and record somewhere quiet.",
}


@dataclass(frozen=True)
class Recommendation:
    recommendation_type: str
    message: str
    start_time_ms: int | None   # on the reference (section) timeline
    end_time_ms: int | None
    priority: int               # 1 = most important


def _ms(seconds):
    return int(round(seconds * 1000))


def _runs(indices, key=lambda i: 0):
    """Group sorted indices into runs of consecutive indices with the same key."""
    runs = []
    for i in indices:
        if runs and i == runs[-1][-1] + 1 and key(i) == key(runs[-1][-1]):
            runs[-1].append(i)
        else:
            runs.append([i])
    return runs


def _label(notes, run):
    names = ", ".join(midi_to_note_name(notes[i].midi_note) for i in run)
    if len(run) == 1:
        return f"Note {run[0] + 1} ({names})"
    return f"Notes {run[0] + 1}\u2013{run[-1] + 1} ({names})"


def _where(run, total):
    centre = (run[0] + run[-1]) / 2 / max(total - 1, 1)
    return "at the start" if centre < 1 / 3 else "in the middle" if centre < 2 / 3 else "at the end"


def _round10(x):
    return int(round(abs(x) / 10.0) * 10)


def _rec(kind, message, notes, run=None):
    start = end = None
    if run:
        start, end = _ms(notes[run[0]].start_s), _ms(notes[run[-1]].end_s)
    return Recommendation(kind, message, start, end, PRIORITY[kind])


def generate_recommendations(metrics: AnalysisMetrics, notes) -> list:
    results = metrics.notes
    total = len(notes)
    recs = []

    t = metrics.transposition
    if t is not None and t.key_offset_semitones != 0:
        # The whole performance sits in another key. Note-by-note advice would only
        # be noise, so say this one thing and stop.
        k = t.key_offset_semitones
        recs.append(_rec(
            "key_suggestion",
            f"Your whole performance sat about {abs(k)} semitone{'s' if abs(k) > 1 else ''} "
            f"{'lower' if k < 0 else 'higher'} than the melody, as if you sang it in a "
            f"different key. Try transposing the melody by {t.suggested_user_semitones:+d} "
            "semitones and analyse again.", notes))
        return recs

    if metrics.analysis_confidence < LOW_CONFIDENCE:
        weakest = min(metrics.confidence_components, key=metrics.confidence_components.get)
        recs.append(_rec("analysis_quality",
                         "Heads-up: this analysis may be less reliable. " + QUALITY_ADVICE[weakest],
                         notes))

    if t is not None and t.octave_shift != 0:
        n = abs(t.octave_shift)
        recs.append(_rec(
            "info",
            f"You sang about {n} octave{'s' if n > 1 else ''} "
            f"{'lower' if t.octave_shift < 0 else 'higher'} than the reference. We compared "
            "you in your own register, so this did not count against you.", notes))

    missed = [r.reference_note_index for r in results if r.pitch_deviation_cents is None]
    for run in _runs(missed):
        recs.append(_rec("missed_note",
                         f"{_label(notes, run)} could not be heard. Listen to the reference "
                         "again and try singing it a little louder and for its full length.",
                         notes, run))

    heard = [r for r in results if r.pitch_deviation_cents is not None]
    off = [r for r in heard if abs(r.pitch_deviation_cents) > PITCH_TOLERANCE_CENTS]
    flat = [r for r in off if r.pitch_deviation_cents < 0]
    sharp = [r for r in off if r.pitch_deviation_cents > 0]
    biased = flat if len(flat) >= len(sharp) else sharp
    if heard and len(biased) / len(heard) >= BIAS_NOTE_FRACTION:
        word = "flat" if biased is flat else "sharp"
        amount = _round10(np.median([r.pitch_deviation_cents for r in biased]))
        recs.append(_rec(
            "consistent_bias",
            f"Most of the phrase was about {amount} cents {word}. Before you start, listen to "
            "the first note and hum it until it matches, then sing the phrase slowly.",
            notes, list(range(total))))
    else:
        sign = lambda i: results[i].pitch_deviation_cents > 0
        for run in _runs([r.reference_note_index for r in off], key=sign):
            devs = [results[i].pitch_deviation_cents for i in run]
            word = "flat" if devs[0] < 0 else "sharp"
            recs.append(_rec(
                "pitch",
                f"{_label(notes, run)} {_where(run, total)} of the phrase "
                f"{'was' if len(run) == 1 else 'were'} consistently {word} "
                f"(about {_round10(np.median(devs))} cents). Try repeating "
                f"{'it' if len(run) == 1 else 'them'} slowly, matching the reference.",
                notes, run))

    limit_ms = TIMING_TOLERANCE_S * 1000
    timing_off = [r for r in heard
                  if r.onset_deviation_ms is not None and abs(r.onset_deviation_ms) > limit_ms]
    if len(timing_off) >= MANY_TIMING_NOTES:
        recs.append(_rec("timing",
                         "Several notes started noticeably off the beat. Try tapping the "
                         "rhythm along with the reference before singing.",
                         notes, list(range(total))))
    else:
        for r in timing_off:
            word = "late" if r.onset_deviation_ms > 0 else "early"
            recs.append(_rec(
                "timing",
                f"You came in {word} on {_label(notes, [r.reference_note_index])} "
                f"(about {_round10(r.onset_deviation_ms)} ms). Practise starting exactly "
                "on the beat; tapping along helps.", notes, [r.reference_note_index]))

    if metrics.voiced_coverage_percentage < LOW_COVERAGE_PERCENT and not missed:
        recs.append(_rec("low_voicing",
                         "Parts of some notes were not clearly detected. Hold each note for "
                         "its full length and keep your voice steady.",
                         notes, list(range(total))))

    if heard and not any(r.priority <= PRIORITY["low_voicing"] for r in recs):
        recs.append(_rec("praise",
                         "Nice work: every note was within tolerance"
                         + (" and on time" if metrics.timing_accuracy_percentage is not None else "")
                         + ". Try a harder section next.", notes))

    recs.sort(key=lambda r: (r.priority, -1 if r.start_time_ms is None else r.start_time_ms))
    return recs