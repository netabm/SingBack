"""Align a singer's pitch track to the reference melody with DTW."""
from dataclasses import dataclass

import librosa
import numpy as np

from singback.pitch_extraction import AudioValidationError
from singback.pitch_math import hz_to_midi

DTW_DECIMATION = 4                  # align at ~46 ms resolution to save memory
PITCH_COST_CAP_SEMITONES = 4.0      # a wrong note is wrong; don't let it dominate
VOICING_MISMATCH_COST = 2.0         # sung-vs-silent mismatch (semitone-equivalent)
MIN_ALIGN_FRAMES = 8                # minimum coarse frames on each side
WARP_PENALTY = 0.3                  # extra cost per stretch/compress step (0 = diagonal)
_STEPS = np.array([[1, 1], [0, 1], [1, 0]])   # diagonal, horizontal, vertical


@dataclass(frozen=True)
class Alignment:
    ref_frame: np.ndarray  # per singer frame: matching reference frame, -1 = outside
    mean_cost: float       # average DTW cost per path step (lower = closer match)


def _voiced_span(f0_hz):
    idx = np.flatnonzero(~np.isnan(f0_hz))
    if idx.size == 0:
        return None
    return int(idx[0]), int(idx[-1]) + 1  # half-open [start, stop)


def _cost_matrix(singer_midi, ref_midi):
    s_voiced = ~np.isnan(singer_midi)[:, None]
    r_voiced = ~np.isnan(ref_midi)[None, :]
    pitch_cost = np.minimum(
        np.abs(singer_midi[:, None] - ref_midi[None, :]),
        PITCH_COST_CAP_SEMITONES)
    return np.where(s_voiced & r_voiced, 
                    pitch_cost,
                    np.where(~s_voiced & ~r_voiced, 0.0, VOICING_MISMATCH_COST))


def align_to_reference(singer_f0_hz, reference_f0_hz, decimation=DTW_DECIMATION):
    """Map every singer frame to a reference frame (monotonic, via DTW)."""
    singer_f0_hz = np.asarray(singer_f0_hz, dtype=float)
    reference_f0_hz = np.asarray(reference_f0_hz, dtype=float)

    s_span = _voiced_span(singer_f0_hz)
    r_span = _voiced_span(reference_f0_hz)
    if s_span is None:
        raise AudioValidationError("No singing detected to align")
    if r_span is None:
        raise ValueError("Reference contains no pitched frames")
    
    (s0, s1), (r0, r1) = s_span, r_span
    singer = hz_to_midi(singer_f0_hz[s0:s1])
    ref = hz_to_midi(reference_f0_hz[r0:r1])
    singer_c, ref_c = singer[::decimation], ref[::decimation]

    if min(len(singer_c), len(ref_c)) < MIN_ALIGN_FRAMES:
        raise AudioValidationError("Recording or reference too short to align")

    cost = _cost_matrix(singer_c, ref_c)
    acc_cost, path = librosa.sequence.dtw(
        C=cost, step_sizes_sigma=_STEPS,
        weights_add=np.array([0.0, WARP_PENALTY, WARP_PENALTY]), 
        backtrack=True)
    path = path[::-1]                                   # start -> end
    i, j = path[:, 0], path[:, 1]
    mean_j = np.bincount(i, weights=j) / np.bincount(i)  # one ref position per coarse frame

    x = np.arange(len(singer)) / decimation
    j_fine = np.interp(x, np.arange(len(singer_c)), mean_j) * decimation
    ref_frame = np.clip(np.rint(j_fine).astype(int), 0, len(ref) - 1) + r0

    out = np.full(len(singer_f0_hz), -1, dtype=int)
    out[s0:s1] = ref_frame
    return Alignment(
        ref_frame=out, 
        mean_cost=float(acc_cost[-1, -1] / len(path)))