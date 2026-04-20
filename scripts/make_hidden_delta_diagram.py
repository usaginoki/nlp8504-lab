"""
Generates an illustrative diagram for Task 4's hidden-state update magnitude metric.

Uses a toy 4-word example with synthesized 8-dim hidden states (real states are
512-dim, compressed here for visibility). Shows the mechanism (words -> hidden
states -> delta between consecutive states) alongside the cognitive
interpretation (small delta = easy integration, large delta = hard integration).

Run:    uv run python scripts/make_hidden_delta_diagram.py
Output: figures/fig5_hidden_delta_diagram.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


# ---------------------------------------------------------------------------
# Toy example: "The cat sat silently"
# First three words build context smoothly; "silently" forces a large update.
# ---------------------------------------------------------------------------
WORDS = ["The", "cat", "sat", "silently"]
HIDDEN_DIM = 8          # schematic — real states are 512-dim
RNG_SEED = 7

# Layout constants (units are matplotlib data units; figure is 14 x 9 inches)
FIG_W, FIG_H = 14.0, 9.0
X_POS = [2.2, 5.4, 8.6, 11.8]
WORD_Y = 0.55           # center y of the word boxes
HIDDEN_Y = 2.1          # bottom y of the hidden-state strips
HIDDEN_H = 2.4          # total height of a strip
STRIP_W = 0.7           # width of each hidden-state strip
ARROW_Y = HIDDEN_Y + HIDDEN_H + 0.55  # y for the delta arrows
CALLOUT_Y = ARROW_Y + 1.6             # y for the interpretation callouts
TITLE_Y = FIG_H - 0.35                # title near the top

# Colors
COLOR_SMALL_DELTA = "#2ca02c"   # green — easy to integrate
COLOR_LARGE_DELTA = "#d62728"   # red   — hard to integrate
COLOR_MID_DELTA   = "#7f7f7f"   # gray  — moderate
LARGE_DELTA_THRESHOLD = 2.0     # tuned for the synthetic example

# ---------------------------------------------------------------------------
# Synthesise hidden states for the toy sentence.
# ---------------------------------------------------------------------------

def synthesize_hidden_states() -> np.ndarray:
    """Build (HIDDEN_DIM, n_words) array with a clear low-delta -> high-delta pattern."""
    rng = np.random.default_rng(RNG_SEED)
    n = len(WORDS)
    h = np.zeros((HIDDEN_DIM, n))
    h[:, 0] = rng.normal(0, 0.5, HIDDEN_DIM)
    # Small update for the next two words (expected continuations)
    h[:, 1] = h[:, 0] + rng.normal(0, 0.35, HIDDEN_DIM)
    h[:, 2] = h[:, 1] + rng.normal(0, 0.35, HIDDEN_DIM)
    # Large update for the last word (unexpected adverb)
    h[:, 3] = h[:, 2] + rng.normal(0, 1.4, HIDDEN_DIM)
    return h


def compute_deltas(hidden: np.ndarray) -> list[float]:
    return [float(np.linalg.norm(hidden[:, i] - hidden[:, i - 1])) for i in range(1, hidden.shape[1])]


def delta_color(delta: float) -> str:
    if delta >= LARGE_DELTA_THRESHOLD:
        return COLOR_LARGE_DELTA
    if delta <= 1.0:
        return COLOR_SMALL_DELTA
    return COLOR_MID_DELTA


# ---------------------------------------------------------------------------
# Drawing helpers.
# ---------------------------------------------------------------------------

def draw_word_boxes(ax: plt.Axes) -> None:
    """Draw the token boxes along the bottom of the figure."""
    for x, word in zip(X_POS, WORDS):
        box = patches.FancyBboxPatch(
            (x - 0.85, WORD_Y - 0.35), 1.7, 0.7,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor="#f0f0f0", edgecolor="#333333", linewidth=1.3,
        )
        ax.add_patch(box)
        ax.text(x, WORD_Y, word, ha="center", va="center",
                fontsize=14, fontweight="bold", color="#111111")


def draw_hidden_state_strip(ax: plt.Axes, x_center: float, values: np.ndarray,
                             index: int) -> None:
    """Render one 8-dim hidden state as a vertical color strip."""
    vmin, vmax = -2.0, 2.0
    cmap = plt.cm.coolwarm
    norm = plt.Normalize(vmin=vmin, vmax=vmax)

    cell_h = HIDDEN_H / HIDDEN_DIM
    for j in range(HIDDEN_DIM):
        # Flip so that index 0 of the vector is at the top
        row_y = HIDDEN_Y + (HIDDEN_DIM - 1 - j) * cell_h
        ax.add_patch(patches.Rectangle(
            (x_center - STRIP_W / 2, row_y),
            STRIP_W, cell_h,
            facecolor=cmap(norm(values[j])),
            edgecolor="white", linewidth=0.8,
        ))

    # Outer border
    ax.add_patch(patches.Rectangle(
        (x_center - STRIP_W / 2, HIDDEN_Y),
        STRIP_W, HIDDEN_H,
        facecolor="none", edgecolor="#222222", linewidth=1.4,
    ))

    # Label below the strip: h_t^L
    ax.text(x_center, HIDDEN_Y - 0.28,
            fr"$h_{{{index + 1}}}^{{\,L}}$", ha="center", va="top",
            fontsize=14, style="italic", color="#111111")

    # Connector from word box to hidden state
    ax.plot([x_center, x_center], [WORD_Y + 0.35, HIDDEN_Y - 0.5],
            color="#999999", linestyle=":", linewidth=1.1)


def draw_delta_arrow(ax: plt.Axes, x_left: float, x_right: float, delta: float) -> None:
    """Draw a two-headed arrow between consecutive hidden states with a delta label."""
    color = delta_color(delta)
    lw = 2.2 if delta >= LARGE_DELTA_THRESHOLD else 1.5

    ax.annotate(
        "",
        xy=(x_right - 0.45, ARROW_Y),
        xytext=(x_left + 0.45, ARROW_Y),
        arrowprops=dict(arrowstyle="<->", color=color, lw=lw),
    )

    mid_x = (x_left + x_right) / 2
    weight = "bold" if delta >= LARGE_DELTA_THRESHOLD else "normal"
    ax.text(
        mid_x, ARROW_Y + 0.28,
        fr"$\|\Delta h\|_2 = {delta:.2f}$",
        ha="center", va="bottom",
        fontsize=13, color=color, fontweight=weight,
    )


def draw_interpretation_annotations(ax: plt.Axes, deltas: list[float]) -> None:
    """Pedagogical callouts tying small/large deltas to cognitive interpretation."""
    # Small-delta callout: left half of the figure, pointing to the first two arrows.
    mid_small = (X_POS[0] + X_POS[2]) / 2
    ax.annotate(
        "Small $\\Delta h$:\nword fits context,\neasy to integrate",
        xy=(mid_small, ARROW_Y + 0.2),
        xytext=(mid_small, CALLOUT_Y),
        ha="center", va="center",
        fontsize=12, color=COLOR_SMALL_DELTA, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLOR_SMALL_DELTA, lw=1.3,
                        connectionstyle="arc3,rad=-0.15"),
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#e8f5e9",
                  edgecolor=COLOR_SMALL_DELTA, linewidth=1.3),
    )

    # Large-delta callout: right half of the figure, pointing to the last arrow.
    mid_large = (X_POS[2] + X_POS[3]) / 2
    ax.annotate(
        "Large $\\Delta h$:\nrepresentation reorganizes,\nhigh integration cost",
        xy=(mid_large, ARROW_Y + 0.2),
        xytext=(mid_large, CALLOUT_Y),
        ha="center", va="center",
        fontsize=12, color=COLOR_LARGE_DELTA, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLOR_LARGE_DELTA, lw=1.3,
                        connectionstyle="arc3,rad=0.15"),
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#ffebee",
                  edgecolor=COLOR_LARGE_DELTA, linewidth=1.3),
    )


def draw_title_and_caption(ax: plt.Axes) -> None:
    ax.text(FIG_W / 2, TITLE_Y,
            "Hidden State Update Magnitude (Task 4)",
            ha="center", va="top", fontsize=19, fontweight="bold", color="#111111")

    ax.text(FIG_W / 2, TITLE_Y - 0.55,
            r"$\mathrm{hidden\_delta}(w_t) \;=\; \|\, h_t^{\,L} - h_{t-1}^{\,L}\,\|_2$",
            ha="center", va="top", fontsize=16, color="#333333", style="italic")


def add_dimension_annotation(ax: plt.Axes) -> None:
    """Small annotation reminding viewers that real hidden states are 512-dim."""
    x = X_POS[0] - 1.4
    y_mid = HIDDEN_Y + HIDDEN_H / 2
    ax.annotate(
        "shown: 8 dims\n(actual: 512-dim\nfinal-layer state)",
        xy=(X_POS[0] - STRIP_W / 2 - 0.05, y_mid),
        xytext=(x, y_mid),
        ha="right", va="center",
        fontsize=9, color="#666666", style="italic",
        arrowprops=dict(arrowstyle="->", color="#888888", lw=0.9),
    )


# ---------------------------------------------------------------------------
# Main.
# ---------------------------------------------------------------------------

def main() -> None:
    hidden = synthesize_hidden_states()
    deltas = compute_deltas(hidden)

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, FIG_H)
    ax.set_aspect("equal")
    ax.axis("off")

    draw_title_and_caption(ax)

    for i, x in enumerate(X_POS):
        draw_hidden_state_strip(ax, x, hidden[:, i], index=i)

    draw_word_boxes(ax)

    for i, delta in enumerate(deltas):
        draw_delta_arrow(ax, X_POS[i], X_POS[i + 1], delta)

    draw_interpretation_annotations(ax, deltas)
    add_dimension_annotation(ax)

    out_path = Path("figures/fig5_hidden_delta_diagram.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved {out_path}")

    # Also print the toy deltas for reference
    print("Toy deltas computed:")
    for i, d in enumerate(deltas):
        print(f"  ||h_{i+2} - h_{i+1}||_2 = {d:.3f}")


if __name__ == "__main__":
    main()
