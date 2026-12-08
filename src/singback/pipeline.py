"""The analysis engine's single entry point (what the Celery worker will call)."""
from dataclasses import dataclass

from singback.alignment import Alignment, align_to_reference
from singback.feedback import generate_recommendations
from singback.metrics import AnalysisMetrics, compute_metrics
from singback.pitch_extraction import (HOP_LENGTH, TARGET_SR, PitchTrack, clean_pitch_track,
                                       extract_pitch)
from singback.reference import ReferenceCurve, reference_curve_on_grid
from singback.transposition import resolve_transposition


@dataclass(frozen=True)
class PerformanceAnalysis:
    metrics: AnalysisMetrics
    track: PitchTrack            # kept so the UI can plot detected pitch
    reference: ReferenceCurve    # reference curve actually compared against
    alignment: Alignment
    notes: list                  # reference notes after transposition
    recommendations: list
    removed_noise_frames: int = 0   # voiced frames discarded as out-of-range noise


def analyze_performance(audio, sr, notes, user_semitones=0, auto_octave=True):
    track, removed = clean_pitch_track(extract_pitch(audio, sr))
    shifted, transposition = resolve_transposition(
        notes, 
        track.f0_hz, 
        user_semitones=user_semitones, 
        auto_octave=auto_octave)
    
    reference = reference_curve_on_grid(shifted, TARGET_SR, HOP_LENGTH)
    alignment = align_to_reference(track.f0_hz, reference.f0_hz)
    metrics = compute_metrics(track, reference, shifted, alignment, transposition)
    recommendations = generate_recommendations(metrics, shifted)
    
    return PerformanceAnalysis(
        metrics, 
        track, 
        reference, 
        alignment, 
        shifted,
        recommendations, 
        removed)