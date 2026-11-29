import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

GREEN = "#21A038"
BLUE = "#0098F8"
YELLOW = "#F1E813"
BLACK = "#000000"
WHITE = "#FFFFFF"
GREEN_DARK = "#0D6E27"
GREEN_LIGHT = "#8DD9A3"
MINT = "#BFEACB"
GRAY = "#8C8C8C"
GRAY_LIGHT = "#E6E6E6"
ERROR_RED = "#D64545"
TRAIN_LINE = BLUE
VALID_LINE = "#7A4FE0"
TEST_LINE = GREEN
NEUTRAL_LINE = GRAY

CATEGORY_PALETTE = [
    GREEN,
    BLUE,
    "#7A4FE0",
    GREEN_DARK,
    "#5B8DEF",
    "#F29E4C",
    GRAY,
    GREEN_LIGHT,
    "#2EC4B6",
    "#0B4F6C",
    "#D64545",
    "#B8B8B8",
]

DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "diverging_blue_green", [BLUE, WHITE, GREEN]
)
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list(
    "sequential_green", [WHITE, MINT, GREEN, GREEN_DARK]
)


def category_color(i):
    return CATEGORY_PALETTE[i % len(CATEGORY_PALETTE)]


def apply_default_style():
    mpl.rcParams.update({
        "figure.dpi": 100,
        "figure.facecolor": WHITE,
        "axes.facecolor": WHITE,
        "axes.edgecolor": GRAY,
        "axes.grid": True,
        "grid.color": GRAY_LIGHT,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.prop_cycle": mpl.cycler(color=CATEGORY_PALETTE),
        "legend.frameon": False,
        "font.size": 10,
    })