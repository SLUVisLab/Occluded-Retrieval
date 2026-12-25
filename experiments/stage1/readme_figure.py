"""Animated figure for the stage-1 README: mask-aware pooling next to visible-token encoding.

Writes docs/figures/stage1/mask_methods.svg. The hotel room is drawn here from simple shapes, so no dataset
photo is involved. Which patches count as hidden is computed from the drawn silhouette with the rule stage 1
uses: a patch is hidden if any of its pixels is in the occlusion mask.

The animation is plain CSS inside the SVG, which GitHub plays in a README. Without animation (print, PDF, or a
reader who asked for reduced motion) the figure shows its finished state, with every step visible.

Usage: python experiments/stage1/readme_figure.py
"""

from __future__ import annotations

import math
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "docs/figures/stage1/mask_methods.svg"

N, CELL, GAP = 5, 26, 2  # patches per side, patch size, gap between patches
PITCH = CELL + GAP
SIDE = N * PITCH - GAP
ENC_CELL, ENC_PITCH = 19, 38  # smaller and spread out inside the encoder, so the attention lines are visible
ENC_SIDE = (N - 1) * ENC_PITCH + ENC_CELL
X_PHOTO, X_ENC, X_OUT, X_VEC = 34, 244, 500, 710
ENC_PAD = 13
ROW_H = 316
LOOP = 15.0  # seconds

INK, SOFT, LINE = "#1f2933", "#52606d", "#9aa5b1"
BLUE, HOLE, LEAK = "#5b8fc7", "#111111", "#e07b1a"

# the person-shaped occlusion mask: (cx, cy, r) for the head, (x, y, w, h, rx) for the body and legs
HEAD = (83, 42, 10)
BOXES = [(66, 53, 34, 44, 9), (69, 90, 12, 44, 3), (85, 90, 12, 44, 3)]


def in_hole(x: float, y: float) -> bool:
    if math.hypot(x - HEAD[0], y - HEAD[1]) <= HEAD[2]:
        return True
    return any(bx <= x <= bx + w and by <= y <= by + h for bx, by, w, h, _ in BOXES)


def is_hidden(i: int) -> bool:
    x0, y0 = (i % N) * PITCH, (i // N) * PITCH
    return any(in_hole(x0 + dx, y0 + dy) for dx in range(CELL + 1) for dy in range(CELL + 1))


HIDDEN = [i for i in range(N * N) if is_hidden(i)]
VISIBLE = [i for i in range(N * N) if i not in HIDDEN]


def scene() -> str:
    head = f'<circle cx="{HEAD[0]}" cy="{HEAD[1]}" r="{HEAD[2]}"/>'
    body = "".join(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}"/>' for x, y, w, h, r in BOXES)
    return f"""<g id="scene">
<rect width="{SIDE}" height="{SIDE}" fill="#ead9bd"/>
<rect y="100" width="{SIDE}" height="38" fill="#a9695a"/>
<path d="M0 108H138M0 118H138M0 128H138" stroke="#c98d7c" stroke-width="2" stroke-dasharray="6 5"/>
<rect x="8" y="10" width="42" height="46" fill="#8cc4e8" stroke="#ffffff" stroke-width="3"/>
<path d="M29 10V56M8 33H50" stroke="#ffffff" stroke-width="2"/>
<path d="M2 6H14V62H2ZM44 6H56V62H44Z" fill="#6f9a72"/>
<rect x="106" y="12" width="26" height="20" fill="#f7f3ea" stroke="#8a5a33" stroke-width="3"/>
<path d="M109 29L117 19L122 25L125 21L130 29Z" fill="#7aa37c"/>
<rect x="4" y="66" width="8" height="52" rx="2" fill="#7a4a28"/>
<rect x="8" y="84" width="104" height="28" rx="4" fill="#f4f1ea"/>
<rect x="44" y="84" width="68" height="30" rx="4" fill="#3f6f9f"/>
<rect x="13" y="76" width="26" height="12" rx="5" fill="#ffffff" stroke="#d5cdbd"/>
<rect x="116" y="88" width="20" height="26" fill="#7a4a28"/>
<rect x="124" y="68" width="4" height="20" fill="#5b4636"/>
<path d="M118 70L122 54H130L134 70Z" fill="#f2b84b"/>
<g fill="{HOLE}">{head}{body}</g></g>"""


def defs() -> str:
    patches = "".join(
        f'<g id="p{i}"><g clip-path="url(#cell)"><use href="#scene" x="{-(i % N) * PITCH}" y="{-(i // N) * PITCH}"/>'
        "</g></g>"
        for i in range(N * N)
    )
    arrow = (
        '<marker id="{0}" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="{2}" markerHeight="{2}" orient="auto">'
        '<path d="M0 0L8 4L0 8Z" fill="{1}"/></marker>'
    )
    return (
        f'<defs><clipPath id="cell"><rect width="{CELL}" height="{CELL}" rx="2"/></clipPath>{scene()}{patches}'
        f"{arrow.format('flow', SOFT, 7)}{arrow.format('leak', LEAK, 5)}</defs>"
    )


def keyframes(name: str, stops: list[tuple[float, str]]) -> str:
    """Stops are (seconds, css). Everything fades out just before the loop restarts."""
    return f"@keyframes {name}{{" + "".join(f"{100 * t / LOOP:.2f}%{{{css}}}" for t, css in stops) + "}"


def appear(name: str, t0: float, t1: float, origin: str = "") -> str:
    """Fade in, or with an origin transform: travel from there to the element's own place."""
    start, end = f"opacity:0;transform:{origin or 'none'}", "opacity:1;transform:none"
    early = [] if t0 == 0 else [(0, start)]
    return keyframes(
        name,
        early
        + [(t0, start), (t0 + 0.25, f"opacity:1;transform:{origin}" if origin else start), (t1, end)]
        + [(LOOP - 0.5, end), (LOOP - 0.1, "opacity:0;transform:none"), (LOOP, "opacity:0;transform:none")],
    )


def style() -> str:
    # each patch carries its own starting point in --x and --y
    from_photo = f"translate(var(--x),var(--y)) scale({CELL / ENC_CELL:.3f})"
    from_enc = f"translate(var(--x),var(--y)) scale({ENC_CELL / CELL:.3f})"
    # the hidden patches stop in the gap between the photo and the encoder, then fall
    stop = SIDE - min(i % N for i in HIDDEN) * PITCH + 1
    anims = {
        "enter": appear("enter", 1.2, 2.8, from_photo),
        "attend": appear("attend", 2.9, 3.6),
        "leave": appear("leave", 6.6, 8.2, from_enc),
        "strike": appear("strike", 8.4, 9.0),
        "average": appear("average", 9.6, 10.4),
        # row B: the hidden patches set off with the others, stop before the encoder and fall away
        "drop": keyframes(
            "drop",
            [(0, "opacity:0;transform:none"), (1.2, "opacity:0;transform:none"), (1.3, "opacity:1;transform:none")]
            + [(2.0, f"opacity:1;transform:translate({stop}px,0)"), (2.3, f"opacity:1;transform:translate({stop}px,0)")]
            + [
                (3.1, f"opacity:0;transform:translate({stop}px,42px)"),
                (LOOP, f"opacity:0;transform:translate({stop}px,42px)"),
            ],
        ),
        # row A: the hidden outputs arrive in full, then fade once they are struck out
        "fade": keyframes("fade", [(0, "opacity:1"), (8.4, "opacity:1"), (9.0, "opacity:.22"), (LOOP, "opacity:.22")]),
    }
    rules = "".join(f".{k}{{animation:{k} {LOOP}s ease-in-out infinite both}}" for k in anims)
    return f"""<style>
text{{font-family:-apple-system,'Segoe UI',Helvetica,Arial,sans-serif;fill:{INK}}}
.t{{font-size:19px;font-weight:600}}.h{{font-size:14px;font-weight:600;fill:{SOFT}}}.c{{font-size:14.5px}}
.drop{{opacity:0}}.fade{{opacity:.22}}
{"".join(anims.values())}
{rules}
.run{{animation:run 1s linear infinite}}@keyframes run{{to{{stroke-dashoffset:-9}}}}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}
</style>"""


def enc_xy(i: int) -> tuple[float, float]:
    return (i % N) * ENC_PITCH, (i // N) * ENC_PITCH


def grid_xy(i: int) -> tuple[float, float]:
    return (i % N) * PITCH, (i // N) * PITCH


def travel(cls: str, here: tuple[float, float], origin: tuple[float, float], body: str) -> str:
    """One patch at `here` that arrives from `origin`; both are relative to the same group."""
    dx, dy = origin[0] - here[0], origin[1] - here[1]
    return (
        f'<g transform="translate({here[0]:g} {here[1]:g})">'
        f'<g class="{cls}" style="--x:{dx:g}px;--y:{dy:g}px">{body}</g></g>'
    )


def attention(pairs: list[tuple[int, int]], color: str, width: float, marker: str = "") -> str:
    out = []
    for a, b in pairs:
        (xa, ya), (xb, yb) = enc_xy(a), enc_xy(b)
        c = ENC_CELL / 2
        length = math.hypot(xb - xa, yb - ya)
        ux, uy = (xb - xa) / length, (yb - ya) / length
        edge = c / max(abs(ux), abs(uy))  # distance from a patch's centre to its border along the line
        x1, y1 = xa + c + ux * edge, ya + c + uy * edge
        x2, y2 = xb + c - ux * (edge + 1), yb + c - uy * (edge + 1)
        out.append(f"M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}")
    return "".join(
        f'<path class="run" d="{d}" stroke="{color}" stroke-width="{width}" stroke-dasharray="5 4" fill="none"{marker}/>'
        for d in out
    )


def neighbours(sources: list[int], targets: list[int]) -> list[tuple[int, int]]:
    """Pairs of touching patches, diagonals included, from sources to targets."""
    near = lambda a, b: max(abs(a % N - b % N), abs(a // N - b // N)) == 1  # noqa: E731
    return [(a, b) for a in sources for b in targets if a != b and near(a, b)]


def caption(x: float, y: float, lines: list[str]) -> str:
    return "".join(
        f'<text class="c" x="{x:.0f}" y="{y + 18 * k:.0f}" text-anchor="middle">{s}</text>' for k, s in enumerate(lines)
    )


def flow(x1: float, x2: float, y: float) -> str:
    return f'<path d="M{x1} {y}H{x2}" stroke="{SOFT}" stroke-width="2" marker-end="url(#flow)"/>'


def row(pooling: bool, y0: float) -> str:
    top = y0 + 40
    grid_y = top + ENC_PAD + (ENC_SIDE - SIDE) / 2  # photo and outputs are centred on the encoder
    mid = top + ENC_PAD + ENC_SIDE / 2
    at = lambda i: f'x="{(i % N) * PITCH}" y="{(i // N) * PITCH}"'  # noqa: E731
    slot = f'width="{CELL}" height="{CELL}" rx="2" fill="none" stroke="{LINE}" stroke-dasharray="3 3"'
    title = (
        "Mask-aware pooling: hidden patches are left out at the end"
        if pooling
        else "Visible-token encoding: hidden patches are removed at the start"
    )
    out = [f'<text class="t" x="{X_PHOTO}" y="{y0 + 18}">{title}</text>']

    # 1. photo, cut into patches
    photo = "".join(f'<use href="#p{i}" {at(i)}/>' for i in range(N * N))
    if not pooling:
        photo += "".join(
            f'<rect {at(i)} width="{CELL}" height="{CELL}" rx="2" fill="none" stroke="{LEAK}" stroke-width="2"/>'
            for i in HIDDEN
        )
    out.append(f'<g transform="translate({X_PHOTO} {grid_y})">{photo}</g>')
    out.append(flow(X_PHOTO + SIDE + 10, X_ENC - ENC_PAD - 8, mid))

    # 2. encoder
    box = ENC_SIDE + 2 * ENC_PAD
    out.append(
        f'<rect x="{X_ENC - ENC_PAD}" y="{top}" width="{box}" height="{box}" rx="10" fill="#eef2f7" stroke="{LINE}"/>'
    )
    inside = HIDDEN + VISIBLE if pooling else VISIBLE
    grey = [(a, b) for a, b in neighbours(VISIBLE, VISIBLE) if a < b]
    lines = attention(grey, LINE, 1.4)
    if pooling:
        lines += attention(neighbours(HIDDEN, VISIBLE), LEAK, 1.8, ' marker-end="url(#leak)"')
    small = slot.replace(f'width="{CELL}" height="{CELL}"', f'width="{ENC_CELL}" height="{ENC_CELL}"')
    enc = "" if pooling else "".join(f'<rect x="{enc_xy(i)[0]}" y="{enc_xy(i)[1]}" {small}/>' for i in HIDDEN)
    enc += f'<g class="attend">{lines}</g>'
    shift_x, shift_y = X_PHOTO - X_ENC, grid_y - (top + ENC_PAD)  # photo grid, seen from the encoder's
    for i in inside:
        origin = (grid_xy(i)[0] + shift_x, grid_xy(i)[1] + shift_y)
        enc += travel(
            "enter", enc_xy(i), origin, f'<g transform="scale({ENC_CELL / CELL:.3f})"><use href="#p{i}"/></g>'
        )
    out.append(f'<g transform="translate({X_ENC} {top + ENC_PAD})">{enc}</g>')
    if not pooling:
        falling = "".join(f'<use href="#p{i}" {at(i)}/>' for i in HIDDEN)
        out.append(f'<g transform="translate({X_PHOTO} {grid_y})"><g class="drop">{falling}</g></g>')
    out.append(flow(X_ENC + ENC_SIDE + ENC_PAD + 8, X_OUT - 10, mid))

    # 3. patch outputs
    def output(i: int, body: str) -> str:
        origin = (enc_xy(i)[0] + X_ENC - X_OUT, enc_xy(i)[1] - shift_y)
        return travel("leave", grid_xy(i), origin, body)

    tile = f'<rect width="{CELL}" height="{CELL}" rx="2" fill='
    outputs = ""
    for i in VISIBLE:
        shade = 0.72 + 0.28 * ((i * 7) % 5) / 4
        dot = f'<circle cx="{CELL / 2}" cy="{CELL / 2}" r="4.5" fill="{LEAK}"/>' if pooling else ""
        outputs += output(i, f'{tile}"{BLUE}" fill-opacity="{shade:.2f}"/>{dot}')
    slots = "".join(f"<rect {at(i)} {slot}/>" for i in range(N * N))
    hidden_out = strikes = ""
    if pooling:
        hidden_out = f'<g class="fade">{"".join(output(i, f"{tile}{chr(34)}{HOLE}{chr(34)}/>") for i in HIDDEN)}</g>'
        for i in HIDDEN:
            x, y = (i % N) * PITCH + 7, (i // N) * PITCH + 7
            strikes += f"M{x} {y}l12 12m0 -12l-12 12"
        strikes = f'<path class="strike" d="{strikes}" stroke="{INK}" stroke-width="2.4" stroke-linecap="round"/>'
    out.append(f'<g transform="translate({X_OUT} {grid_y})">{slots}{hidden_out}{outputs}{strikes}</g>')
    out.append(flow(X_OUT + SIDE + 10, X_VEC - 10, mid))

    # 4. average
    cells = "".join(
        f'<rect x="{k * 20}" width="18" height="30" rx="2" fill="{BLUE}" fill-opacity="{0.35 + 0.65 * ((k * 5 + 2 + 3 * (not pooling)) % 8) / 7:.2f}"/>'
        for k in range(8)
    )
    frame = "".join(
        f'<rect x="{k * 20}" width="18" height="30" rx="2" fill="none" stroke="{LINE}" stroke-dasharray="3 3"/>'
        for k in range(8)
    )
    out.append(f'<g transform="translate({X_VEC} {mid - 15})">{frame}<g class="average">{cells}</g></g>')

    y = top + box + 22
    text = (
        [
            ["Every patch goes in,", "hidden ones included."],
            ["Visible patches also", "read hidden ones (orange)."],
            ["Hidden outputs are left", "out. The rest have still", "read hidden ones (dots)."],
            ["Average of the", "visible outputs."],
        ]
        if pooling
        else [
            ["Hidden patches", "are removed."],
            ["Visible patches only", "read each other."],
            ["Only visible patches", "come out. None has", "read a hidden one."],
            ["Average of the", "visible outputs."],
        ]
    )
    centres = [X_PHOTO + SIDE / 2, X_ENC + ENC_SIDE / 2, X_OUT + SIDE / 2, X_VEC + 79]
    out += [caption(cx, y, lines) for cx, lines in zip(centres, text)]
    return "\n".join(out)


def main() -> None:
    width, head = 900, 44
    height = head + 2 * ROW_H
    centres = [X_PHOTO + SIDE / 2, X_ENC + ENC_SIDE / 2, X_OUT + SIDE / 2, X_VEC + 79]
    names = ["1. Photo in patches", "2. Encoder", "3. Patch outputs", "4. Retrieval vector"]
    heads = "".join(
        f'<text class="h" x="{x:.0f}" y="26" text-anchor="middle">{s}</text>' for x, s in zip(centres, names)
    )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-labelledby="ti de">
<title id="ti">Mask-aware pooling and visible-token encoding</title>
<desc id="de">Two rows show the same photo passing through the encoder. In mask-aware pooling all patches enter, the visible patches read the hidden ones, and the hidden outputs are left out of the average. In visible-token encoding the hidden patches are removed before the encoder, so no patch ever reads a hidden one.</desc>
{style()}
{defs()}
<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="10" fill="#ffffff" stroke="#d5dbe1"/>
{heads}
<path d="M{X_PHOTO} {head + ROW_H - 6}H{width - X_PHOTO}" stroke="#d5dbe1"/>
{row(True, head)}
{row(False, head + ROW_H + 8)}
</svg>
"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(svg)
    print(
        f"{len(HIDDEN)} of {N * N} patches hidden; wrote {OUT.relative_to(OUT.parents[3])} ({len(svg) / 1024:.0f} KB)"
    )


if __name__ == "__main__":
    main()
