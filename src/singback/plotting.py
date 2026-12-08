"""Static analysis figure: reference vs detected pitch, plus per-note deviation."""
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from singback.metrics import EFFECTIVE_PITCH_TOLERANCE_CENTS
from singback.pitch_math import hz_to_midi, midi_to_note_name

COLORS = {"ok": "#2e9d57", "off": "#d64545", "missed": "#e0952b", "idle": "#9aa0a6"}


def _status(result):
    if result.pitch_deviation_cents is None:
        return "missed"
    return "ok" if result.is_accurate else "off"


def plot_analysis(analysis, path, title=None):
    metrics, notes = analysis.metrics, analysis.notes
    ref, track, alignment = analysis.reference, analysis.track, analysis.alignment
    status = [_status(r) for r in metrics.notes]

    fig = Figure(figsize=(11, 7), layout="constrained")
    ax, ax_dev = fig.subplots(2, 1, gridspec_kw={"height_ratios": [3, 1.4]})

    # --- top: reference notes and the singer's pitch, on the reference timeline ---
    for n, st in zip(notes, status):
        ax.hlines(n.midi_note, n.start_s, n.end_s, linewidth=14, color=COLORS[st], alpha=0.25)

    matched = alignment.ref_frame >= 0
    ref_frames = alignment.ref_frame[matched]
    note_of_frame = ref.note_index[ref_frames]
    dot_colors = [COLORS[status[k]] if k >= 0 else COLORS["idle"] for k in note_of_frame]
    ax.scatter(ref.times_s[ref_frames], hz_to_midi(track.f0_hz[matched]), c=dot_colors, s=7)

    sung = hz_to_midi(track.f0_hz[matched])
    sung = sung[np.isfinite(sung)]
    lo = min([n.midi_note for n in notes] + ([np.percentile(sung, 1)] if sung.size else [])) - 3
    hi = max([n.midi_note for n in notes] + ([np.percentile(sung, 99)] if sung.size else [])) + 3
    ticks = list(range(int(np.floor(lo)), int(np.ceil(hi)) + 1))

    ax.set_yticks(ticks, [midi_to_note_name(m) for m in ticks])
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Reference time (s): your performance is aligned onto the melody")
    ax.set_ylabel("Pitch")
    ax.grid(alpha=0.2)
    ax.legend(handles=[Patch(color=COLORS["ok"], label="within tolerance"),
                       Patch(color=COLORS["off"], label="out of tune"),
                       Patch(color=COLORS["missed"], label="not heard")],
              loc="upper right", fontsize=8)

    # --- bottom: per-note pitch deviation in cents ---
    xs = np.arange(1, len(notes) + 1)
    heights = [0.0 if r.pitch_deviation_cents is None else r.pitch_deviation_cents
               for r in metrics.notes]
    ax_dev.bar(xs, heights, color=[COLORS[s] for s in status])
    ax_dev.axhspan(-EFFECTIVE_PITCH_TOLERANCE_CENTS, EFFECTIVE_PITCH_TOLERANCE_CENTS, color="gray", alpha=0.12)
    ax_dev.axhline(0, color="black", linewidth=0.8)
    for x, r in zip(xs, metrics.notes):
        if r.pitch_deviation_cents is None:
            ax_dev.text(x, 0, "not\nheard", ha="center", va="bottom", fontsize=7)
    ax_dev.set_xticks(xs, [f"{i}\n{midi_to_note_name(n.midi_note)}"
                           for i, n in zip(xs, notes)])
    ax_dev.set_ylabel("Deviation (cents)\n+ sharp / \u2212 flat")
    ax_dev.set_xlabel("Note")

    timing = ("n/a" if metrics.timing_accuracy_percentage is None
              else f"{metrics.timing_accuracy_percentage:.0f}%")
    fig.suptitle(
        (title + "\n" if title else "")
        + f"Pitch accuracy {metrics.pitch_accuracy_percentage:.0f}%  |  "
          f"median deviation {metrics.median_pitch_deviation_cents:+.0f} cents  |  "
          f"timing {timing}  |  coverage {metrics.voiced_coverage_percentage:.0f}%  |  "
          f"confidence {metrics.analysis_confidence:.2f}", fontsize=10)
    fig.savefig(path, dpi=120)