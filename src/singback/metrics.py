"""Performance metrics: how a sung performance compares with the reference."""
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.stats import theilslopes

from singback.alignment import Alignment
from singback.pitch_extraction import AudioValidationError, PitchTrack
from singback.pitch_math import cents_between, hz_to_midi
from singback.reference import ReferenceCurve
from singback.transposition import Transposition

ALGORITHM_VERSION = "0.1.0"

PITCH_TOLERANCE_CENTS = 50.0   # a frame/note is "in tune" within +-50 cents
PITCH_MEASUREMENT_MARGIN_CENTS = 5.0   # pYIN reports pitch on a 10-cent grid (+-5 cents)
EFFECTIVE_PITCH_TOLERANCE_CENTS = PITCH_TOLERANCE_CENTS + PITCH_MEASUREMENT_MARGIN_CENTS
ONSET_GRACE_S = 0.10           # ignore the first 100 ms after a note starts (glides)
TIMING_TOLERANCE_S = 0.25      # onset within +-150 ms of the expected time
MIN_NOTE_VOICED_FRAMES = 3     # fewer voiced frames than this = note not heard
MIN_TEMPO_RATIO, MAX_TEMPO_RATIO = 0.5, 2.0
MIN_NOTES_FOR_TIMING = 3
MIN_EVAL_FRAMES = 100          # ~1.2 s of comparable singing for full confidence
GLITCH_JUMP_SEMITONES = 7.0    # frame-to-frame jumps above this look like tracker errors
GLITCH_FRACTION_LIMIT = 0.05


@dataclass(frozen=True)
class NoteResult:
    reference_note_index: int
    target_midi_note: int
    detected_midi_note: float | None
    pitch_deviation_cents: float | None   # None = note was not heard
    onset_deviation_ms: float | None
    pitch_confidence: float | None
    is_accurate: bool
    segment_start_ms: int | None
    segment_end_ms: int | None
    onset_ms: int | None = None


@dataclass(frozen=True)
class AnalysisMetrics:
    algorithm_version: str
    pitch_accuracy_percentage: float
    median_pitch_deviation_cents: float
    timing_accuracy_percentage: float | None
    voiced_coverage_percentage: float
    analysis_confidence: float
    confidence_components: dict = field(default_factory=dict)
    transposition: Transposition | None = None
    notes: list = field(default_factory=list)


def timing_deviations(note_starts, onsets):
    """Onset errors (seconds) after removing a global delay and a global tempo ratio."""
    x, y = np.asarray(note_starts), np.asarray(onsets)
    if len(x) < MIN_NOTES_FOR_TIMING:
        return None
    slope = theilslopes(y, x)[0]
    if not (MIN_TEMPO_RATIO <= slope <= MAX_TEMPO_RATIO):
        return None
    # scipy's own intercept forces the line through the median note, which makes
    # that one note look perfect and everyone else look early or late. Using the
    # median of the residuals centres the errors on zero instead.
    intercept = float(np.median(y - slope * x))
    return y - (slope * x + intercept)


def _confidence(track, eval_frames, transposition):
    voiced_prob = track.voiced_prob[eval_frames]
    midi = hz_to_midi(track.f0_hz)
    both = np.isfinite(midi[1:]) & np.isfinite(midi[:-1])
    jumps = np.abs(np.diff(midi))[both] > GLITCH_JUMP_SEMITONES
    glitch_fraction = float(jumps.mean()) if jumps.size else 0.0

    components = {
        "voicing": float(np.mean(voiced_prob)),
        "enough_data": min(1.0, len(eval_frames) / MIN_EVAL_FRAMES),
        "transposition": 0.5 if (transposition and transposition.is_ambiguous) else 1.0,
        "tracker_stability": 1.0 - min(1.0, glitch_fraction / GLITCH_FRACTION_LIMIT),
    }
    return min(components.values()), components


def compute_metrics(track: PitchTrack, reference: ReferenceCurve, notes,
                    alignment: Alignment, transposition=None,
                    tolerance_cents=EFFECTIVE_PITCH_TOLERANCE_CENTS) -> AnalysisMetrics:
    f0 = track.f0_hz
    times = track.times_s
    frame_s = track.hop_length / track.sr

    aligned = alignment.ref_frame >= 0
    safe_ref = np.clip(alignment.ref_frame, 0, None)
    frame_note = np.where(aligned, reference.note_index[safe_ref], -1)
    frame_ref_f0 = np.where(aligned, reference.f0_hz[safe_ref], np.nan)
    cents = cents_between(f0, frame_ref_f0)
    voiced = ~np.isnan(f0)

    results, eval_chunks = [], []
    onsets = {}            # note index -> singer onset time
    voiced_fraction = {}   # note index -> share of aligned frames that are voiced
    for k, note in enumerate(notes):
        frames = np.flatnonzero(frame_note == k)
        voiced_frames = frames[voiced[frames]]
        voiced_fraction[k] = len(voiced_frames) / len(frames) if len(frames) else 0.0
        if len(voiced_frames) < MIN_NOTE_VOICED_FRAMES:
            results.append(NoteResult(k, note.midi_note, None, None, None, None, False,
                                      None, None))
            continue

        onset = float(times[voiced_frames[0]])
        onsets[k] = onset
        body = voiced_frames[times[voiced_frames] - onset >= ONSET_GRACE_S]
        if len(body) < MIN_NOTE_VOICED_FRAMES:        # very short note: use everything
            body = voiced_frames
        eval_chunks.append(body)

        deviation = float(np.median(cents[body]))
        results.append(NoteResult(
            reference_note_index=k,
            target_midi_note=note.midi_note,
            detected_midi_note=float(np.median(hz_to_midi(f0[body]))),
            pitch_deviation_cents=deviation,
            onset_deviation_ms=None,
            pitch_confidence=float(np.mean(track.voiced_prob[body])),
            is_accurate=abs(deviation) <= tolerance_cents,
            segment_start_ms=int(round(times[frames[0]] * 1000)),
            segment_end_ms=int(round((times[frames[-1]] + frame_s) * 1000)),
            onset_ms=int(round(onset * 1000)),
        ))

    if not eval_chunks:
        raise AudioValidationError("Could not hear the melody in this recording")
    eval_frames = np.concatenate(eval_chunks)
    eval_cents = cents[eval_frames]

    # --- timing ---------------------------------------------------------
    timing_pct = None
    heard = sorted(onsets)
    deviations = timing_deviations([notes[k].start_s for k in heard],
                                    [onsets[k] for k in heard])
    if deviations is not None:
        timing_pct = float(100.0 * np.mean(np.abs(deviations) <= TIMING_TOLERANCE_S))
        for k, d in zip(heard, deviations):
            results[k] = replace(results[k], onset_deviation_ms=float(d * 1000.0))

    # --- coverage: duration-weighted share of each note that was sung ---
    durations = np.array([n.duration_s for n in notes])
    fractions = np.array([voiced_fraction[k] for k in range(len(notes))])
    coverage = float(100.0 * np.sum(durations * fractions) / np.sum(durations))

    confidence, components = _confidence(track, eval_frames, transposition)
    return AnalysisMetrics(
        algorithm_version=ALGORITHM_VERSION,
        pitch_accuracy_percentage=float(100.0 * np.mean(np.abs(eval_cents) <= tolerance_cents)),
        median_pitch_deviation_cents=float(np.median(eval_cents)),
        timing_accuracy_percentage=timing_pct,
        voiced_coverage_percentage=coverage,
        analysis_confidence=float(confidence),
        confidence_components=components,
        transposition=transposition,
        notes=results,
    )