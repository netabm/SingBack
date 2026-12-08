"""Command line tool: analyse a recording against a reference MIDI melody."""
import argparse
import sys
from pathlib import Path

from singback.pipeline import analyze_performance
from singback.pitch_extraction import AudioValidationError, load_audio, voiced_runs
from singback.pitch_math import hz_to_midi, midi_to_note_name
from singback.plotting import plot_analysis
from singback.reference import InvalidReferenceError, load_reference_notes


def build_parser():
    p = argparse.ArgumentParser(prog="singback-analyze", description=__doc__)
    p.add_argument("recording", type=Path, help="audio file (wav, flac, ogg; mp3/m4a need ffmpeg)")
    p.add_argument("reference", type=Path, help="reference melody (.mid)")
    p.add_argument("--semitones", type=int, default=0,
                   help="transpose the reference by this many semitones (your chosen key)")
    p.add_argument("--no-auto-octave", action="store_true",
                   help="do not correct for singing in a different octave")
    p.add_argument("--runs", action="store_true",
                   help="also list the first voiced stretches (to debug how a take starts)")
    p.add_argument("--out", type=Path, help="where to save the figure (default: next to the recording)")
    return p


def _fmt(value, fmt, suffix=""):
    if value is None:
        return "n/a"
    if "+" in fmt and format(value, ".0f") in ("-0", "0"):
        value = 0.0                      # avoid printing "-0"
    return format(value, fmt) + suffix


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        audio, sr = load_audio(args.recording)
        notes = load_reference_notes(args.reference)
        analysis = analyze_performance(audio, sr, notes, user_semitones=args.semitones,
                                       auto_octave=not args.no_auto_octave)
    except (AudioValidationError, InvalidReferenceError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    m = analysis.metrics
    t = m.transposition
    if t and t.suggested_user_semitones is not None:
        print(f"Hint: try again with  --semitones {t.suggested_user_semitones}")
        print("(the numbers below compare you against the wrong key, so don't trust them)\n")
    print(f"Pitch accuracy:   {m.pitch_accuracy_percentage:.1f}%")
    print(f"Median deviation: {m.median_pitch_deviation_cents:+.1f} cents")
    print(f"Timing accuracy:  {_fmt(m.timing_accuracy_percentage, '.1f', '%')}")
    print(f"Voiced coverage:  {m.voiced_coverage_percentage:.1f}%")
    print(f"Confidence:       {m.analysis_confidence:.2f}  {m.confidence_components}")

    if analysis.removed_noise_frames:
        seconds = analysis.removed_noise_frames * analysis.track.hop_length / analysis.track.sr
        print(f"Ignored {seconds:.2f}s of out-of-range noise (rumble, breaths, bumps)")
    
    if m.transposition and m.transposition.octave_shift:
        print(f"Octave shift detected: {m.transposition.octave_shift:+d}")

    print("\nNote  Target  Deviation  Sung at   Timing    Result")
    for r in m.notes:
        sung_at = "n/a" if r.onset_ms is None else f"{r.onset_ms / 1000:.2f}s"
        print(f"{r.reference_note_index + 1:>4}  {midi_to_note_name(r.target_midi_note):<6}  "
              f"{_fmt(r.pitch_deviation_cents, '+.0f'):>9}  {sung_at:>7}  "
              f"{_fmt(r.onset_deviation_ms, '+.0f', 'ms'):>8}  "
              f"{'ok' if r.is_accurate else 'not heard' if r.pitch_deviation_cents is None else 'off'}")

    if args.runs:
        print("\nVoiced stretches (first 8):")
        for start, end, hz in voiced_runs(analysis.track)[:8]:
            print(f"  {start:5.2f}s - {end:5.2f}s  ({end - start:4.2f}s)  "
                  f"~{midi_to_note_name(hz_to_midi(hz))}")

    print("\nFeedback:")
    for rec in analysis.recommendations:
        print(f" - {rec.message}")

    out = args.out or args.recording.with_name(args.recording.stem + "_analysis.png")
    plot_analysis(analysis, out, title=f"{args.recording.name} vs {args.reference.name}")
    print(f"\nFigure saved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())