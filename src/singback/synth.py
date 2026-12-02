import numpy as np

DEFAULT_SR = 22050


def tone(freq_hz, duration_s, sr=DEFAULT_SR, amplitude=0.5,
         harmonics=(1.0,), fade_ms=10.0):
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    
    n = int(round(duration_s * sr))

    if freq_hz <= 0:
        return np.zeros(n, dtype=np.float32)

    t = np.arange(n) / sr

    signal = np.zeros(n)
    for k, weight in enumerate(harmonics, start=1):
        if freq_hz * k < sr / 2:
            signal += weight * np.sin(2 * np.pi * freq_hz * k * t)
    signal *= amplitude / max(np.max(np.abs(signal)), 1e-12)

    fade_n = min(int(sr * fade_ms / 1000), n // 2)
    if fade_n > 0:
        ramp = np.linspace(0.0, 1.0, fade_n)
        signal[:fade_n] *= ramp
        signal[-fade_n:] *= ramp[::-1]
    return signal.astype(np.float32)

    
def melody(notes, sr=DEFAULT_SR, **tone_kwargs):
    return np.concatenate([tone(f, d, sr=sr, **tone_kwargs) for f, d in notes])