import numpy as np
import soundfile as sf
from helpers import MELODY, make_notes

from singback.cli import main
from singback.midi_authoring import write_melody_midi
from singback.pipeline import analyze_performance
from singback.plotting import plot_analysis
from singback.synth import DEFAULT_SR, render_notes


def _reference_midi(tmp_path):
    path = tmp_path / "ref.mid"
    # tempo 60: 1 beat = 1 s; same notes as MELODY (seconds)
    write_melody_midi(path, [(p, s, d) for p, s, d in MELODY], tempo_bpm=60)
    return path


def test_plot_writes_a_png(tmp_path):
    notes = make_notes(MELODY)
    analysis = analyze_performance(render_notes(notes), DEFAULT_SR, notes)
    out = tmp_path / "fig.png"
    plot_analysis(analysis, out, title="test")
    assert out.stat().st_size > 5_000
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_cli_runs_end_to_end(tmp_path, capsys):
    wav = tmp_path / "take.wav"
    sf.write(wav, render_notes(make_notes(MELODY)), DEFAULT_SR)
    out = tmp_path / "result.png"
    code = main([str(wav), str(_reference_midi(tmp_path)), "--out", str(out)])
    text = capsys.readouterr().out
    assert code == 0 and out.exists()
    assert "Pitch accuracy" in text and "Nice work" in text


def test_cli_reports_unreadable_audio(tmp_path, capsys):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"this is not audio")
    code = main([str(bad), str(_reference_midi(tmp_path))])
    assert code == 1
    assert "Error" in capsys.readouterr().err


def test_cli_reports_silent_recording(tmp_path, capsys):
    wav = tmp_path / "silence.wav"
    sf.write(wav, np.zeros(DEFAULT_SR * 3, dtype=np.float32), DEFAULT_SR)
    assert main([str(wav), str(_reference_midi(tmp_path))]) == 1
    assert "silent" in capsys.readouterr().err.lower()


def test_cli_suggests_a_transposition_when_the_key_is_different(tmp_path, capsys):
    wav = tmp_path / "low.wav"
    sf.write(wav, render_notes(make_notes(MELODY), detune_cents=-500), DEFAULT_SR)
    code = main([str(wav), str(_reference_midi(tmp_path)), "--out", str(tmp_path / "o.png")])
    text = capsys.readouterr().out
    assert code == 0
    assert "--semitones -5" in text
    assert "different key" in text


def test_cli_accepts_the_suggested_transposition(tmp_path, capsys):
    wav = tmp_path / "low.wav"
    sf.write(wav, render_notes(make_notes(MELODY), detune_cents=-500), DEFAULT_SR)
    main([str(wav), str(_reference_midi(tmp_path)), "--semitones", "-5",
          "--out", str(tmp_path / "o.png")])
    text = capsys.readouterr().out
    assert "Nice work" in text and "Hint:" not in text


def test_cli_can_list_voiced_stretches(tmp_path, capsys):
    wav = tmp_path / "take.wav"
    sf.write(wav, render_notes(make_notes(MELODY)), DEFAULT_SR)
    main([str(wav), str(_reference_midi(tmp_path)), "--runs", "--out", str(tmp_path / "o.png")])
    text = capsys.readouterr().out
    assert "Voiced stretches" in text and "C4" in text