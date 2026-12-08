## Validation on real recordings

The analysis engine was tested with synthetic singers (known pitch and timing)
and with takes of a real voice singing a C-major scale. The real recordings
found four problems the synthetic tests had missed:

1. **Singing in a different key.** A scale sung 5 semitones lower made every
   comparison meaningless. The engine now detects whole-performance offsets and
   suggests a transposition instead of grading note by note.
2. **Noise detected as pitch.** Rumble and microphone bumps were tracked as
   voiced frames at ~65 Hz (the pitch tracker's lower bound) and shifted the
   first note's timing by 0.8 s. Frames more than 15 semitones from the
   singer's median pitch are now discarded, and the amount is reported.
3. **Biased timing fit.** The robust line fit used its default intercept, which
   forces the line through the median note and made 14 of 15 notes look early.
   The intercept is now the median of the residuals.
4. **Pitch resolution.** pYIN reports pitch on a 10-cent grid, so the in-tune
   tolerance includes a 5-cent measurement margin.

### Known limitations
- Timing assumes one steady tempo; held notes appear as small deviations.
- Onsets come from pitch-based alignment, so they are only reliable to ~100 ms
  for legato singing.
- Thresholds (grace period, tolerances, confidence limits) are provisional and
  calibrated on a handful of takes by a single singer.
- Repeated identical notes with no gap are hard to separate.