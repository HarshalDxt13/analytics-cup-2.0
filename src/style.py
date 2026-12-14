"""Shared look for every presentation figure."""

import matplotlib.pyplot as plt

# Config
FONTS = ["Liberation Sans", "Arial", "DejaVu Sans"]
TITLE_SIZE = 15
SUBTITLE_SIZE = 12
LABEL_SIZE = 10.5
NOTE_SIZE = 9
LEFT = 0.02                 

ATTACK = "#257de0"
DEFEND = "#f47230"
RED = "#c8432b"
TEXT = "#191919"
MUTED = "#6b6b6b"
FADED = "#d0d0d0"


def apply():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": FONTS,
        "font.size": LABEL_SIZE,
        "text.color": TEXT,
        "axes.titlesize": SUBTITLE_SIZE,
        "axes.titlelocation": "left",
        "figure.facecolor": "white",
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.25,
    })


def axis(ax):
    """Plain axes for the working charts: no top or right spine, light horizontal grid."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def title(fig, text, y=0.98):
    fig.suptitle(text, x=LEFT, y=y, ha="left", va="top", fontsize=TITLE_SIZE, color=TEXT)


def note(fig, text, y=0.01):
    fig.text(LEFT, y, text, fontsize=NOTE_SIZE, color=MUTED, va="bottom")
