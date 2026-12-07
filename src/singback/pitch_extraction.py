from dataclasses import dataclass

import librosa
import numpy as np

TARGET_SR = 22050
FRAME_LENGTH = 2048
HOP_LENGTH = 256
FMIN_HZ = float(librosa.note_to_hz("C2"))   # ~65 Hz
FMAX_HZ = float(librosa.note_to_hz("C6"))   # ~1047 Hz


class AudioValidationError(ValueError):
    """Raised when audio cannot be analysed (empty, silent, too short...)."""


@dataclass(frozen=True)
class PitchTrack:
    times_s: np.ndarray
    f0_hz: np.ndarray        # NaN where no pitch was detected
    voiced_flag: np.ndarray
    voiced_prob: np.ndarray
    sr: int
    hop_length: int


def load_audio(path):
    """Load a file as mono float32 at TARGET_SR."""
    try:
        y, sr = librosa.load(path, sr=TARGET_SR, mono=True)
    except Exception as exc:  # missing file, unsupported codec, corrupt data...
        raise AudioValidationError(f"Cannot read audio file: {exc}") from exc
    return y, sr


def preprocess(y, sr):
    y = np.asarray(y)

    if y.size == 0:
        raise AudioValidationError("Audio is empty")
    
    if y.ndim > 1:
        y = librosa.to_mono(y)

    y = y.astype(np.float32, copy=False)

    if not np.all(np.isfinite(y)):
        raise AudioValidationError("Audio contains NaN or infinite values")
    
    if sr != TARGET_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)

    if y.size < FRAME_LENGTH:
        raise AudioValidationError("Audio is too short to analyse")
    
    if np.max(np.abs(y)) < 1e-4:
        raise AudioValidationError("Audio is silent")
    
    return y, TARGET_SR


def extract_pitch(y, sr, *, fmin=FMIN_HZ, fmax=FMAX_HZ,
                  frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH):
    y, sr = preprocess(y, sr)
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y, fmin=fmin, fmax=fmax, sr=sr,
        frame_length=frame_length, hop_length=hop_length,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)
    return PitchTrack(times, f0, voiced_flag, voiced_prob, sr, hop_length)