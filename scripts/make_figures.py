"""Regenerate the report figures.

The numbers below are the final results reported in the paper (copied from the Colab outputs).
Run: python scripts/make_figures.py   (writes PDFs into report/figures/)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent.parent / "report" / "figures"
# Okabe-Ito colour-blind-safe palette
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#E69F00", "#009E73", "#6b7280"
CONFIGS = ["Baseline", "RAG", "RAG + Prompting"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False})


def correctness_figure() -> None:
    """Stacked bars of correct / partial / wrong answers on the 16 answerable questions."""
    data = {"Correct": [4, 11, 13], "Partial": [5, 4, 1], "Wrong": [7, 1, 2]}
    colours = {"Correct": GREEN, "Partial": ORANGE, "Wrong": "#D55E00"}
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    left = [0, 0, 0]
    for label, values in data.items():
        ax.barh(CONFIGS, values, left=left, color=colours[label], label=label, height=0.55)
        for i, v in enumerate(values):
            if v:
                ax.text(left[i] + v / 2, i, str(v), ha="center", va="center", color="white", fontsize=8,
                        fontweight="bold")
        left = [a + b for a, b in zip(left, values)]
    ax.invert_yaxis()
    ax.set_xlim(0, 16)
    ax.set_xlabel("Answerable questions (n = 16)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22), frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_correctness.pdf")
    plt.close(fig)


def error_figure() -> None:
    """Correctness by whether retrieval surfaced every needed paper (RAG + Prompting shown with RAG)."""
    groups = ["Factual,\nall papers\nretrieved (11)", "Synthesis,\nsome papers\nretrieved (5)"]
    rag = {"Correct": [9, 2], "Partial": [1, 3], "Wrong": [1, 0]}
    imp = {"Correct": [9, 4], "Partial": [1, 0], "Wrong": [1, 1]}
    colours = {"Correct": GREEN, "Partial": ORANGE, "Wrong": "#D55E00"}
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    width = 0.34
    for offset, (name, d) in zip((-width / 2 - 0.02, width / 2 + 0.02), (("RAG", rag), ("RAG+P", imp))):
        bottom = [0, 0]
        for label, vals in d.items():
            xs = [i + offset for i in range(2)]
            ax.bar(xs, vals, width, bottom=bottom, color=colours[label], label=label if name == "RAG" else None)
            for x, v, b in zip(xs, vals, bottom):
                if v:
                    ax.text(x, b + v / 2, str(v), ha="center", va="center", color="white", fontsize=7,
                            fontweight="bold")
            bottom = [a + b for a, b in zip(bottom, vals)]
        for i in range(2):
            ax.text(i + offset, -0.9, name, ha="center", va="top", fontsize=6.5, color=GREY)
    ax.set_xticks(range(2), groups)
    ax.tick_params(axis="x", pad=14)
    ax.set_ylabel("Questions")
    ax.set_ylim(0, 12)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2), frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_error_analysis.pdf")
    plt.close(fig)


def _box(ax, xy, w, h, text, fc, ec, dashed=False, fs=7.5):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec,
                                lw=1.2, ls="--" if dashed else "-"))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.25)


def _arrow(ax, a, b, colour=GREY, style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=9, lw=1.1, color=colour))


def architecture_figure() -> None:
    """Final system architecture including external services; every box shown is implemented."""
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 7.8)
    ax.axis("off")
    ext = dict(fc="#f3f4f6", ec=GREY)
    own = dict(fc="#e6f1fa", ec=BLUE)
    out = dict(fc="#e8f5ef", ec=GREEN)

    ax.text(0.1, 7.55, "External services", fontsize=7.5, color=GREY, fontweight="bold")
    _box(ax, (0.1, 6.35), 3.0, 0.95, "arXiv API\n(metadata, PDFs)", fs=7, **ext)
    _box(ax, (3.5, 6.35), 4.6, 0.95, "Hugging Face Hub\n(Mistral, MiniLM, RoBERTa-MNLI)", fs=7, **ext)
    _box(ax, (8.5, 6.35), 4.2, 0.95, "Google Colab (T4 GPU)\n+ Google Drive (storage)", fs=7, **ext)

    ax.text(0.1, 5.75, "Indexing (offline)", fontsize=7.5, color=BLUE, fontweight="bold")
    _box(ax, (0.1, 4.45), 2.2, 1.0, "Collect + extract\ntext (pypdf)\n14 papers", **own)
    _box(ax, (2.7, 4.45), 2.2, 1.0, "Clean + chunk\n1,000 chars,\n200 overlap", **own)
    _box(ax, (5.3, 4.45), 2.2, 1.0, "Embed (MiniLM)\n1,043 chunks\n384-d vectors", **own)
    _box(ax, (7.9, 4.45), 2.2, 1.0, "FAISS flat\ninner-product\nindex", **own)
    for x in (2.3, 4.9, 7.5):
        _arrow(ax, (x, 4.95), (x + 0.4, 4.95))
    _arrow(ax, (1.5, 6.35), (1.2, 5.45), GREY, "-|>")
    _arrow(ax, (5.8, 6.35), (6.4, 5.45), GREY, "-|>")

    ax.text(0.1, 3.85, "Answering (per question)", fontsize=7.5, color=BLUE, fontweight="bold")
    _box(ax, (0.1, 2.35), 2.0, 1.0, "Question\n(25-item set)", **own)
    _box(ax, (2.5, 2.35), 2.4, 1.0, "Retrieve top-4\npassages (cosine)", **own)
    _box(ax, (5.3, 2.35), 2.8, 1.0, "Prompt builder\n1 Baseline, 2 RAG,\n3 RAG + rules", **own)
    _box(ax, (8.5, 2.35), 2.4, 1.0, "Mistral-7B-Instruct\n4-bit, greedy\n(local weights)", fs=7, **own)
    _arrow(ax, (2.1, 2.85), (2.5, 2.85))
    _arrow(ax, (4.9, 2.85), (5.3, 2.85))
    _arrow(ax, (8.1, 2.85), (8.5, 2.85))
    _arrow(ax, (9.1, 4.45), (4.0, 3.35), BLUE)  # index -> retrieve
    ax.text(0.1, 2.12, "Baseline skips retrieval", fontsize=6.3, color=GREY)
    ax.text(5.0, 3.78, "index lookup", fontsize=6.5, color=BLUE)

    ax.text(0.1, 1.75, "Evaluation (all implemented)", fontsize=7.5, color=GREEN, fontweight="bold")
    _box(ax, (0.1, 0.25), 2.2, 1.2, "Abstention\ncheck (regex)", **out, fs=7)
    _box(ax, (2.55, 0.25), 2.4, 1.2, "NLI hallucination\ncheck (RoBERTa-\nMNLI)", **out, fs=7)
    _box(ax, (5.2, 0.25), 2.4, 1.2, "Citation check\n(quote found in\ncited passage)", **out, fs=7)
    _box(ax, (7.85, 0.25), 2.4, 1.2, "Manual validation +\nblind correctness\nlabels", **out, fs=7)
    _box(ax, (10.5, 0.25), 2.6, 1.2, "Error analysis\n(retrieval coverage\nvs correctness)", **out, fs=7)
    for x in (1.2, 3.75, 6.4, 9.05, 11.8):
        _arrow(ax, (9.7 if x > 9 else 9.7, 2.35), (x, 1.45), GREEN)
    _box(ax, (11.3, 2.35), 2.7, 1.0, "Answers saved\nas JSON files", fs=7, fc="#fff7e6", ec=ORANGE)
    _arrow(ax, (10.9, 2.85), (11.3, 2.85), ORANGE)
    fig.savefig(OUT / "system_architecture_final.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    correctness_figure()
    error_figure()
    architecture_figure()
    print("figures written to", OUT)
