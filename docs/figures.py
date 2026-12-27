"""Draws the schematics of ALGORITHM.md. The waveforms are computed from a simple model of a spike, not taken from a recording.
Run: python docs/figures.py"""

from pathlib import Path

import numpy as np

INK, SOFT, LINE, ZONE, ACCENT = "#14110f", "#595762", "#dcdbe2", "#f1f2fb", "#1d2bd8"
BLUE, ORANGE, GREEN, PURPLE, GRAY = "#257de0", "#f47230", "#00a583", "#7b4bb3", "#b9b8c2"
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


class Svg:
    """A picture with a white background, so that it can be read on dark pages too."""

    def __init__(self, w, h, label, css=""):
        head = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="{FONT}" role="img"'
        ends = "".join(
            f'<marker id="a{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{c}"/></marker>'
            for c in (INK, SOFT)
        )
        self.o = [
            f'{head} aria-label="{label}"><style>{css}</style><defs>{ends}</defs>',
            f'<rect width="{w}" height="{h}" rx="8" fill="#fff"/>',
        ]

    def add(self, s):
        self.o.append(s)

    def text(self, x, y, s, size=15, fill=INK, weight=400, anchor="start", more=""):
        for i, row in enumerate(s if isinstance(s, (list, tuple)) else [s]):
            self.add(
                f'<text x="{x:.1f}" y="{y + i * size * 1.35:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
                f'text-anchor="{anchor}"{more}>{row}</text>'
            )

    def path(self, x, y, color, width=2.0):
        p = "M" + "L".join(f"{a:.1f} {b:.1f}" for a, b in zip(x, y))
        self.add(
            f'<path d="{p}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>'
        )

    def box(self, x, y, w, h, fill="#fff", stroke=INK, r=6):
        self.add(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
        )

    def arrow(self, d, color=INK):
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.5" marker-end="url(#a{color[1:]})"/>')

    def save(self, path):
        Path(path).write_text("\n".join(self.o + ["</svg>"]) + "\n")


def steps(path):
    s = Svg(
        1000,
        330,
        "The result of the sorter and the recording go in. The motion is measured and templates are made. Five rounds repeat "
        "matching, splitting, merging and following the motion. After a final cleaning and a safety check, a new sorting is returned.",
    )
    s.add(f'<rect x="374" y="20" width="400" height="290" rx="10" fill="{ZONE}"/>')
    s.text(574, 178, "Five rounds", 16, INK, 600, "middle")
    s.text(574, 198, "The last one is only a match.", 13, SOFT, 400, "middle")
    boxes = [
        (8, 60, 140, "Sorter's result", "only read", 0),
        (8, 208, 140, "Recording", "only read", 0),
        (190, 134, 150, "Prepare", "motion, templates", 0),
        (396, 76, 150, "Match", "find the spikes", 1),
        (602, 76, 150, "Split", "mixed units", 1),
        (602, 224, 150, "Merge", "divided neurons", 1),
        (396, 224, 150, "Follow the motion", "improve templates", 1),
        (822, 24, 170, "Final cleaning", "leave out noise", 0),
        (822, 134, 170, "Safety check", "put back lost neurons", 0),
        (822, 244, 170, "New sorting", "with a table of changes", 0),
    ]
    for x, y, w, a, b, strong in boxes:
        s.box(x, y, w, 62, ACCENT if strong else "#fff", ACCENT if strong else INK)
        s.text(x + w / 2, y + 27, a, 15, "#fff" if strong else INK, 600, "middle")
        s.text(x + w / 2, y + 47, b, 13, "#fff" if strong else SOFT, 400, "middle")
    for d in (
        "M148 91H168V156H187",
        "M148 239H168V174H187",
        "M340 165H366V107H393",
        "M546 107H599",
        "M677 138V221",
        "M602 255H549",
        "M471 224V141",
        "M471 76V55H819",
        "M907 86V131",
        "M907 196V241",
    ):
        s.arrow(d)
    s.save(path)


T = np.linspace(-0.7, 1.4, 90)  # ms


def spike(t, w=0.16, k=0.35):
    return -np.exp(-((t / w) ** 2)) + k * np.exp(-(((t - 3.1 * w) / (1.75 * w)) ** 2))


def templates(path, move=10.0):
    y = np.arange(5) * 20.0  # depth of the channels, um
    size = lambda z: np.exp(-((y - z) ** 2) / (2 * 13.0**2))  # size on each channel of the spike of a neuron at depth z
    kernel = lambda a, b: np.exp(-((a[:, None] - b[None]) ** 2) / (2 * 20.0**2))
    before, after = size(40.0), size(40.0 + move)
    moved = (
        kernel(y + move, y) @ np.linalg.inv(kernel(y, y) + 0.01 * np.eye(5)) @ after
    )  # interpolated between channels
    loss = 1 - moved.max() / before.max()
    s = Svg(
        1000,
        500,
        "Four panels with the waveform of one neuron on five channels. After the brain moves, the spike lies on other channels. When "
        "the data are moved back by interpolation, the spike is smaller than the template. When the template is moved, it fits.",
    )
    X, top, dy, W = [70, 290, 530, 780], 118, 64, 145
    s.box(502, 16, 230, 468, "#fdf6f0", "#f3dccb", 8)
    s.box(752, 16, 230, 468, "#eff6fd", "#cbe0f6", 8)
    heads = [
        ("Recorded before", "", INK),
        ("Recorded after", f"The brain moved by {move:.0f} µm.", INK),
        ("Move the data", "Usual motion correction", "#b3490f"),
        ("Move the template", "This package", "#1a62b5"),
    ]
    for x, (a, b, c) in zip([40, 262, 520, 770], heads):
        s.text(x, 46, a, 17, c, 600)
        s.text(x, 68, b, 14, SOFT)
    row = lambda c: top + (4 - c) * dy

    def stack(x, a, color, width):
        for c in range(5):
            s.path(x + (T - T[0]) / (T[-1] - T[0]) * W, row(c) - spike(T) * a[c] * 62, color, width)

    for x, z in ((X[0], 40.0), (X[1], 40.0 + move)):
        s.box(x - 26, top - 24, 10, 4 * dy + 48, ZONE, LINE, 5)
        for c in range(5):
            s.add(f'<rect x="{x - 25}" y="{row(c) - 4}" width="8" height="8" fill="{SOFT}"/>')
        s.add(f'<circle cx="{x - 42}" cy="{top + (4 - z / 20) * dy:.1f}" r="9" fill="{GREEN}"/>')
    stack(X[0], before, INK, 2.5)
    stack(X[1], after, INK, 2.5)
    stack(X[2], before, GRAY, 7)
    stack(X[2], moved, ORANGE, 2.5)
    stack(X[3], after, GRAY, 7)
    stack(X[3], after, BLUE, 2.5)
    s.arrow("M452 246H494", SOFT)
    s.text(520, 446, ["The spike does not fit. It has", f"become {100 * loss:.0f}% too small."], 14)
    s.text(770, 446, ["The recorded spike fits", "without any change."], 14)
    s.add(f'<circle cx="28" cy="466" r="9" fill="{GREEN}"/>')
    s.text(44, 471, "Neuron", 14, SOFT)
    s.path([122, 156], [466, 466], GRAY, 7)
    s.text(166, 471, "Template", 14, SOFT)
    s.path([262, 296], [466, 466], ORANGE, 2.5)
    s.path([262, 296], [472, 472], BLUE, 2.5)
    s.text(306, 471, "Spike", 14, SOFT)
    s.save(path)


def matching(path):
    n = 1500
    x = np.linspace(0, 50, n)
    units = [
        (GREEN, 1.0, 0.42, (6, 24.2, 41)),
        (PURPLE, 0.68, 0.70, (14.5, 25.7, 35)),
        (ORANGE, 0.42, 0.5, (9.8, 19.6, 30.3, 46)),
    ]
    parts = [(c, sum(a * spike(x - t, w, 0.33) for t in at)) for c, a, w, at in units]
    noise = np.convolve(np.random.default_rng(4).normal(0, 1, n + 6), np.ones(4) / 4, "same")[3:-3] * 0.085
    s = Svg(
        1000,
        480,
        "Three traces. The first is a recording with spikes of three neurons, two of which overlap. The second shows the templates "
        "of the three units at the times that were found. The third is the recording minus the templates, in which only noise is left.",
    )
    at = 240 + x / 50 * 736
    for y, a, b in (
        (118, "Recording", ["One channel"]),
        (270, "Matched spikes", ["Templates of three units", "at the times found"]),
        (420, "What is left", ["Recording minus", "templates"]),
    ):
        s.text(24, y - 6, a, 17, INK, 600)
        s.text(24, y + 17, b, 14, SOFT)
    s.path(at, 118 - (sum(p for _, p in parts) + noise) * 62, INK, 1.8)
    for color, p in parts:
        on = np.abs(p) > 0.004
        for q in np.split(np.arange(n), np.flatnonzero(np.diff(on.astype(int))) + 1):
            if on[q[0]]:
                s.path(at[q], 270 - p[q] * 62, color, 3)
    s.path(at, 420 - noise * 62, INK, 1.8)
    s.add(f'<path d="M24 206H976M24 362H976" stroke="{LINE}" stroke-width="1.5"/>')
    o = 240 + 24.9 / 50 * 736
    s.text(o, 44, "Two spikes overlap", 14, SOFT, 400, "middle")
    s.arrow(f"M{o:.0f} 52V92", SOFT)
    s.save(path)


if __name__ == "__main__":
    here = Path(__file__).parent
    steps(here / "steps.svg")
    templates(here / "templates.svg")
    matching(here / "matching.svg")
