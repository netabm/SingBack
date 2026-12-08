# SingBack

**SingBack** is a Python-based singing analysis project that evaluates how accurately a singer performs a reference melody.

The analysis engine processes vocal recordings, extracts pitch information, aligns the performance with a reference melody, and evaluates pitch accuracy and timing. It also provides performance feedback and visualizations to help singers identify areas for improvement.

The project is currently under active development.

## Features

- **Pitch Extraction:** Extracts fundamental frequency (F0) from audio recordings using pYIN.
- **Melody Alignment:** Aligns the singer's performance with a reference melody using Dynamic Time Warping (DTW).
- **Pitch Evaluation:** Measures pitch accuracy and deviation from reference notes in cents.
- **Timing Evaluation:** Evaluates note onset accuracy while accounting for global timing and tempo differences.
- **Transposition Detection:** Detects whole-performance key offsets and suggests transposition adjustments.
- **Octave Adjustment:** Detects when a melody is sung an octave higher or lower than the reference and automatically adjusts the comparison.
- **Confidence Scoring:** Estimates the reliability of analysis results.
- **Practice Feedback:** Generates recommendations based on the analysis results.
- **Visualization:** Generates plots comparing the reference melody with the detected vocal pitch.

## How It Works

The analysis pipeline follows these steps:

1. **Audio Input:** Loads a vocal recording.
2. **Pitch Extraction:** Uses pYIN to estimate the singer's fundamental frequency over time.
3. **Pitch Track Cleanup:** Filters out pitch estimates that are inconsistent with the singer's overall vocal range.
4. **Reference Alignment:** Aligns the extracted pitch track with the reference MIDI melody using DTW.
5. **Performance Evaluation:** Calculates pitch and timing metrics for individual notes and the overall performance.
6. **Feedback Generation:** Produces practice recommendations and visualizations based on the analysis.

## Tech Stack

- **Python**
- **NumPy** – Numerical computations.
- **librosa** – Audio processing and pitch extraction.
- **pYIN** – Fundamental frequency estimation.
- **PrettyMIDI** – MIDI reference melody processing.
- **SciPy** – Statistical and signal-processing utilities.
- **Matplotlib** – Analysis visualizations.
- **pytest** – Automated testing.

## Installation

### Requirements

- Python 3.10 or higher
- FFmpeg (required for audio format conversion)

Clone the repository:

```bash
git clone https://github.com/netabm/SingBack.git
cd SingBack
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```powershell
.venv\Scripts\activate
```

On macOS / Linux:

```bash
source .venv/bin/activate
```

Install the project and development dependencies:

```bash
pip install -e ".[dev]"
```

## Usage

SingBack currently provides a command-line interface (CLI) for analyzing vocal recordings.

The analysis requires:
- A vocal recording in WAV format.
- A reference melody in MIDI format.

### Preparing an Audio Recording

If your recording is in another format, you can convert it to WAV using FFmpeg.

For example, to convert an MP3 recording:

```bash
ffmpeg -i recording.mp3 -ar 22050 -ac 1 recording.wav
```

This converts the recording to a mono WAV file sampled at 22,050 Hz.

### Running an Analysis

Run the analysis using the SingBack CLI:

```bash
singback analyze <audio_file.wav> <reference_file.mid>
```

For example:

```bash
singback-analyze data/my_take.wav data/reference/major_scale.mid
```

To see all available options:

```bash
singback-analyze --help
```

The CLI reports pitch accuracy, median pitch deviation, timing accuracy, voiced coverage, and confidence. It also displays note-level analysis and practice feedback.

Analysis plots are saved as image files.

## Example Output

Example results from a real vocal recording:

```text
Pitch accuracy:   95.6%
Median deviation: +10.0 cents
Timing accuracy:  100.0%
Voiced coverage:  95.8%
Confidence:       0.94

Feedback: Nice work: every note was within tolerance and on time.
```

The engine also generates visualizations comparing the reference melody with the detected vocal pitch.

![SingBack pitch analysis](docs/my_take_analysis.png)

## Understanding the Results

- **Pitch Accuracy:** The percentage of analyzed notes sung within the
  configured pitch tolerance. For example, 87% means that 87% of the
  evaluated notes were considered in tune.
- **Median Deviation:** The median pitch difference between the sung notes
  and the reference, measured in cents. Positive values indicate singing
  above the reference; negative values indicate singing below it.
- **Timing Accuracy:** The percentage of notes whose timing deviation
  falls within the configured timing tolerance.
- **Voiced Coverage:** The proportion of the reference performance duration
  for which a valid singing pitch was detected.
- **Confidence:** An estimate of how reliable the analysis is, based on
  factors such as voiced coverage, available data, transposition detection,
  and pitch-tracker stability.

## Validation & Engineering Decisions

### Validation on Real Recordings

The analysis engine was tested with synthetic singers (known pitch and timing) and with takes of a real voice singing a C-major scale. Testing with real vocal recordings revealed several issues that were not captured by synthetic test cases:

1. **Singing in a different key.** A scale sung 5 semitones lower made every comparison meaningless. The engine now detects whole-performance offsets and suggests a transposition instead of grading note by note.
2. **Noise detected as pitch.** Rumble and microphone bumps were tracked as voiced frames at approximately 65 Hz (the pitch tracker's lower bound) and shifted the first note's timing by 0.8 seconds. Frames more than 15 semitones from the singer's median pitch are now discarded, and the amount removed is reported.
3. **Biased timing fit.** The robust line fit used its default intercept, which forced the line through the median note and made 14 of 15 notes appear early. The intercept is now calculated as the median of the residuals.
4. **Pitch resolution.** pYIN reports pitch on a 10-cent grid, so the in-tune tolerance includes a 5-cent measurement margin.

## Testing

The project includes 100 automated tests covering pitch extraction,
pitch calculations, melody alignment, performance metrics, transposition
detection, feedback generation, and the analysis pipeline.

Run the test suite with:

```bash
pytest
```

### Known Limitations

- Timing evaluation assumes a relatively steady tempo; held notes may appear as small deviations.
- Onsets are derived from pitch-based alignment and are only reliable to approximately 100 ms for legato singing.
- Thresholds (grace periods, tolerances, and confidence limits) are provisional and calibrated on a limited number of recordings from a single singer.
- Repeated identical notes with no gap between them are difficult to separate reliably.

## Testing

Run the automated test suite using pytest:

```bash
pytest
```

## Project Status

SingBack is actively being developed.

The current focus is the audio analysis engine and its validation on real vocal recordings. Future development includes a REST API, database integration, and a web-based interface.
