"""Two still figures for the stage-3 README, both about adding a fill to the mean-mask query (the sum).

- docs/figures/stage3/sum_of_vectors.svg: replacing the photo with a fill, next to adding the fill. The
  similarity scores are invented: they show how adding can help and are not results.
- docs/figures/stage3/sum_which_patches.svg: which patch outputs of the fill are averaged before adding. The
  R@10 values are results (probe_reliance.py, dev high, occl-mixed, mean of three seeds).

The room and the person-shaped occlusion mask are the drawing of experiments/stage1/readme_figure.py, so no
dataset photo is involved.

Usage: python experiments/stage3/readme_figure_sum.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "stage1"))
import readme_figure as room

OUT = ROOT / "docs/figures/stage3"
WIDTH, HEIGHT = 900, 606
INK, SOFT, RULE = room.INK, room.SOFT, "#d5dbe1"
MEAN, FILLED = "#2f6db0", "#c2600c"  # the two queries, in the vectors and in the scores
MEAN_COLOR = "#bfa58d"  # about the average color of the drawn room
RIGHT = "#e2f1e5"

SCALE = 0.8
PHOTO = room.SIDE * SCALE
X_PHOTO, X_ENC, X_VEC, X_PLUS, X_LIST = 34, 236, 372, 532, 588
ENC_W, ENC_H, LIST_W = 88, 54, 278

# hotel -> invented similarity to (mean-mask query, filled query)
SCORES = {
    "Right hotel": (0.60, 0.58),
    "Wrong hotel A": (0.63, 0.50),
    "Wrong hotel B": (0.49, 0.62),
}


def silhouette(attrs: str) -> str:
    (cx, cy, r), boxes = room.HEAD, room.BOXES
    body = "".join(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{q}"/>'
        for x, y, w, h, q in boxes
    )
    return f'<g {attrs}><circle cx="{cx}" cy="{cy}" r="{r}"/>{body}</g>'


def defs() -> str:
    empty_room = room.scene().split(f'<g fill="{room.HOLE}">')[0] + "</g>"
    clip = silhouette("").removeprefix("<g >").removesuffix("</g>")
    # what the inpainter makes up: a chair in front of the bed
    chair = (
        '<rect x="68" y="58" width="30" height="34" rx="6" fill="#4f8a57"/>'
        '<path d="M72 66H94M72 74H94" stroke="#3c6e44" stroke-width="2"/>'
        '<rect x="66" y="86" width="34" height="11" rx="3" fill="#6aa673"/>'
        '<path d="M71 97H76V132H71ZM90 97H95V132H90Z" fill="#5b3a22"/>'
    )
    return f"""<defs>{empty_room}<clipPath id="mask">{clip}</clipPath>
<g id="q-mean"><use href="#scene"/>{silhouette(f'fill="{MEAN_COLOR}"')}</g>
<g id="q-filled"><use href="#scene"/><g clip-path="url(#mask)">{chair}</g></g>
<marker id="arrow" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8Z" fill="{SOFT}"/></marker></defs>"""


def text(
    x: float, y: float, s: str, cls: str = "c", anchor: str = "middle", fill: str = ""
) -> str:
    color = f' style="fill:{fill}"' if fill else ""
    return f'<text class="{cls}" x="{x:.0f}" y="{y:.0f}" text-anchor="{anchor}"{color}>{s}</text>'


def arrow(x1: float, y1: float, x2: float, y2: float) -> str:
    return f'<path d="M{x1:.0f} {y1:.0f}L{x2:.0f} {y2:.0f}" stroke="{SOFT}" stroke-width="2" marker-end="url(#arrow)"/>'


def branch(top: float, photo: str, name: str, color: str, shift: int) -> str:
    """One query photo -> encoder -> vector."""
    mid = top + PHOTO / 2
    cells = "".join(
        f'<rect x="{X_VEC + 14 * k}" y="{mid - 14:.0f}" width="12" height="28" rx="2" fill="{color}" '
        f'fill-opacity="{0.35 + 0.6 * ((k * 5 + shift) % 7) / 6:.2f}"/>'
        for k in range(8)
    )
    return (
        f'<g transform="translate({X_PHOTO} {top}) scale({SCALE})"><use href="#{photo}"/></g>'
        + text(X_PHOTO + PHOTO / 2, top + PHOTO + 19, name, "b", fill=color)
        + arrow(X_PHOTO + PHOTO + 12, mid, X_ENC - 6, mid)
        + f'<rect x="{X_ENC}" y="{mid - ENC_H / 2:.0f}" width="{ENC_W}" height="{ENC_H}" rx="8" fill="#eef1f5" stroke="{room.LINE}"/>'
        + text(X_ENC + ENC_W / 2, mid + 5, "Encoder")
        + arrow(X_ENC + ENC_W + 8, mid, X_VEC - 6, mid)
        + cells
    )


def results(mid: float, add: bool) -> str:
    """The gallery in the order of its scores: the filled query alone, or the sum of both."""
    value = {h: sum(s) if add else s[1] for h, s in SCORES.items()}
    order = sorted(value, key=value.get, reverse=True)
    assert (order[0] == "Right hotel") == add  # the point of the figure
    row_h, top = 30, mid - 45
    x_mean, x_fill, x_sum = X_LIST + 148, X_LIST + 204, X_LIST + 256
    best = [max(s[k] for s in SCORES.values()) for k in (0, 1)]
    out = [
        text(
            x_sum, top - 9, "sum" if add else "filled", "s", fill="" if add else FILLED
        )
    ]
    if add:
        out += [
            text(x_mean, top - 9, "mean-mask", "s", fill=MEAN),
            text(x_fill, top - 9, "filled", "s", fill=FILLED),
        ]
    for k, hotel in enumerate(order):
        y = top + k * row_h
        right = hotel == "Right hotel"
        out.append(
            f'<rect x="{X_LIST}" y="{y:.0f}" width="{LIST_W}" height="{row_h - 3}" rx="5" fill="{RIGHT if right else "#f4f6f8"}"/>'
        )
        base = y + 18
        out.append(
            text(X_LIST + 9, base, f"{k + 1}. {hotel}", "b" if right else "c", "start")
        )
        if add:
            a, b = SCORES[hotel]
            out += [
                text(x_mean, base, f"{a:.2f}", "b" if a == best[0] else "c", fill=MEAN),
                text((x_mean + x_fill) / 2, base, "+"),
                text(
                    x_fill, base, f"{b:.2f}", "b" if b == best[1] else "c", fill=FILLED
                ),
                text((x_fill + x_sum) / 2, base, "="),
            ]
        out.append(
            text(
                x_sum,
                base,
                f"{value[hotel]:.2f}",
                "b" if k == 0 else "c",
                fill="" if add else FILLED,
            )
        )
    return "".join(out)


def vector(x: float, mid: float, color: str, shift: int) -> str:
    return "".join(
        f'<rect x="{x + 10 * k:.0f}" y="{mid - 12:.0f}" width="8.5" height="24" rx="2" fill="{color}" '
        f'fill-opacity="{0.35 + 0.6 * ((k * 5 + shift) % 7) / 6:.2f}"/>'
        for k in range(8)
    )


def which_patches() -> str:
    """The filled query goes through the encoder once; three choices of the outputs to average."""
    height, row_h, first = 516, 140, 112
    x_photo, x_enc, x_grid, x_text = 34, 190, 344, 482
    n, cell = room.N, 19
    mids = [first + row_h * k for k in range(3)]
    middle = mids[1]
    rows = (  # label, patches of 196, outputs that count, R@10, gain, seeds
        (
            "The whole fill",
            "all 196",
            set(range(n * n)),
            "44.0",
            "+1.7",
            "3 of 3 seeds",
        ),
        (
            "Its filled patches only",
            "about 103 of 196",
            set(room.HIDDEN),
            "44.1",
            "+1.9",
            "3 of 3 seeds",
        ),
        (
            "Its visible patches only",
            "about 93 of 196",
            set(room.VISIBLE),
            "43.2",
            "+1.0",
            "1 of 3 seeds",
        ),
    )
    side, scale = n * (cell + 2) - 2, SCALE * 1.05
    size = room.SIDE * scale
    lines = "".join(
        f'<path d="M{room.PITCH * k - 1} 0V{room.SIDE}M0 {room.PITCH * k - 1}H{room.SIDE}" stroke="#ffffff" stroke-width="2"/>'
        for k in range(1, n)
    )
    marks = "".join(
        f'<rect x="{(i % n) * room.PITCH}" y="{(i // n) * room.PITCH}" width="{room.CELL}" height="{room.CELL}" '
        f'rx="2" fill="none" stroke="{FILLED}" stroke-width="2.5"/>'
        for i in room.HIDDEN
    )
    out = [
        text(x_photo + size / 2, 26, "1. Filled query", "h"),
        text(x_enc + ENC_W / 2, 26, "2. Encoder", "h"),
        text(x_grid + side / 2, 26, "3. Patch outputs", "h"),
        text(x_text + 104, 26, "4. Average, then add", "h"),
        text(806, 26, "R@10", "h"),
        f'<g transform="translate({x_photo} {middle - size / 2:.1f}) scale({scale:.2f})"><use href="#q-filled"/>{lines}{marks}</g>',
        text(x_photo + size / 2, middle + size / 2 + 19, "Outlined: patches"),
        text(x_photo + size / 2, middle + size / 2 + 37, "with painted pixels"),
        arrow(x_photo + size + 8, middle, x_enc - 6, middle),
        f'<rect x="{x_enc}" y="{middle - ENC_H / 2}" width="{ENC_W}" height="{ENC_H}" rx="8" fill="#eef1f5" stroke="{room.LINE}"/>',
        text(x_enc + ENC_W / 2, middle + 5, "Encoder"),
        text(x_enc + ENC_W / 2, middle + ENC_H / 2 + 19, "runs once, on"),
        text(x_enc + ENC_W / 2, middle + ENC_H / 2 + 37, "all patches"),
    ]
    for (label, count, used, score, gain, seeds), mid in zip(rows, mids, strict=True):
        start = middle + (mid - middle) * 0.12
        out.append(arrow(x_enc + ENC_W + 8, start, x_grid - 10, mid))
        for i in range(n * n):
            x, y = x_grid + (i % n) * (cell + 2), mid - side / 2 + (i // n) * (cell + 2)
            kind = FILLED if i in room.HIDDEN else "#8a9bb0"
            look = (
                f'fill="{kind}" fill-opacity="0.85"'
                if i in used
                else f'fill="none" stroke="{room.LINE}" stroke-dasharray="3 3"'
            )
            out.append(
                f'<rect x="{x}" y="{y:.1f}" width="{cell}" height="{cell}" rx="2" {look}/>'
            )
        out += [
            arrow(x_grid + side + 6, mid, x_text - 6, mid),
            text(x_text, mid - 26, label, "b", "start"),
            vector(
                x_text,
                mid,
                FILLED,
                3 + rows.index((label, count, used, score, gain, seeds)),
            ),
            text(x_text + 40, mid + 31, count, "s"),
            text(x_text + 98, mid + 6, "+", "t"),
            vector(x_text + 116, mid, MEAN, 0),
            text(x_text + 156, mid + 31, "mean-mask query", "s", fill=MEAN),
            arrow(x_text + 206, mid, 752, mid),
            text(806, mid + 2, score, "t"),
            text(806, mid + 22, f"{gain}, {seeds}", "s"),
        ]
    out.append(
        text(
            WIDTH - X_PHOTO,
            height - 16,
            "Gains over the mean-mask query alone (42.2). Dev high, mean of three seeds.",
            "s",
            "end",
        )
    )
    desc = (
        "The filled query goes through the encoder once. Its patch outputs are then averaged in three ways, and each average is "
        "added to the vector of the mean-mask query. All 196 outputs: R@10 44.0. Only the filled patches, about 103: 44.1. "
        "Only the visible patches, about 93: 43.2."
    )
    return page(height, "Which patches of the fill are added", desc, "\n".join(out))


def page(height: int, title: str, desc: str, body: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" role="img" aria-labelledby="ti de">
<title id="ti">{title}</title>
<desc id="de">{desc}</desc>
<style>
text{{font-family:-apple-system,'Segoe UI',Helvetica,Arial,sans-serif;fill:{INK};font-size:14.5px;font-variant-numeric:tabular-nums}}
.t{{font-size:19px;font-weight:600}}.h{{font-size:14px;font-weight:600;fill:{SOFT}}}.b{{font-weight:600}}.s{{font-size:12.5px;fill:{SOFT}}}
</style>
{defs()}
<rect x="0.5" y="0.5" width="{WIDTH - 1}" height="{height - 1}" rx="10" fill="#ffffff" stroke="{RULE}"/>
{body}
</svg>
"""


def replace_or_add() -> str:
    heads = "".join(
        text(x, 26, s, "h")
        for x, s in (
            (X_PHOTO + PHOTO / 2, "1. Query"),
            (X_ENC + ENC_W / 2, "2. Encoder"),
            (X_VEC + 55, "3. Vector"),
            (X_LIST + LIST_W / 2, "4. Search results"),
        )
    )
    one, two = 84, (286, 432)  # tops of the photos
    mid1, mid2 = one + PHOTO / 2, (two[0] + two[1] + PHOTO) / 2
    end = X_VEC + 118
    desc = (
        "Two rows with invented scores. Replace: only the filled query is searched, and wrong hotel B comes first with 0.62, ahead of "
        "the right hotel with 0.58. Add: the vectors of the mean-mask query and the filled query are added and searched once. The right "
        "hotel comes first with 0.60 plus 0.58, although wrong hotel A has the highest score for the mean-mask query and wrong hotel B "
        "for the filled query."
    )
    body = f"""{heads}
{text(X_PHOTO, 64, "Replace: search with the filled query alone", "t", "start")}
{branch(one, "q-filled", "Filled query", FILLED, 3)}
{arrow(end, mid1, X_LIST - 8, mid1)}
{results(mid1, add=False)}
<path d="M{X_PHOTO} 234H{WIDTH - X_PHOTO}" stroke="{RULE}"/>
{text(X_PHOTO, 264, "Add: search with the sum of both vectors", "t", "start")}
{branch(two[0], "q-mean", "Mean-mask query", MEAN, 0)}
{branch(two[1], "q-filled", "Filled query", FILLED, 3)}
{arrow(end, two[0] + PHOTO / 2, X_PLUS - 11, mid2 - 17)}
{arrow(end, two[1] + PHOTO / 2, X_PLUS - 11, mid2 + 17)}
<circle cx="{X_PLUS}" cy="{mid2:.0f}" r="15" fill="#ffffff" stroke="{SOFT}" stroke-width="2"/>
<path d="M{X_PLUS - 7} {mid2:.0f}h14M{X_PLUS} {mid2 - 7:.0f}v14" stroke="{INK}" stroke-width="2.4"/>
{arrow(X_PLUS + 20, mid2, X_LIST - 8, mid2)}
{results(mid2, add=True)}
{text(WIDTH - X_PHOTO, HEIGHT - 16, "Bold: the highest score in its column. The scores are invented to show the idea, they are not results.", "s", "end")}"""
    return page(
        HEIGHT, "Replacing the photo with a fill, and adding the fill", desc, body
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, svg in (
        ("sum_of_vectors", replace_or_add()),
        ("sum_which_patches", which_patches()),
    ):
        (OUT / f"{name}.svg").write_text(svg)
        print(f"wrote {(OUT / name).relative_to(ROOT)}.svg ({len(svg) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
