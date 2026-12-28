"""
Rule-based selections and operations for ARC grids.

A selection is a rule ("largest object", "every red cell") that is evaluated on the
current grid, so one action sequence runs on any input of a task.
"""
import zlib
from functools import lru_cache

import numpy as np
from scipy.ndimage import binary_dilation, label

MAX_SIDE = 30

EIGHT = np.ones((3, 3), dtype=int)


def to_grid(x):
    g = np.asarray(x, dtype=np.int8)
    g.setflags(write=False)
    return g


def background(g):
    """Black if present, otherwise the most common color."""
    return 0 if (g == 0).any() else int(np.bincount(g.ravel()).argmax())


def _components(mask, structure=None):
    labels, n = label(mask, structure)
    return [labels == i for i in range(1, n + 1)]


def objects(g, mode):
    """c4/c8: same-color 4-/8-connected objects. m8: 8-connected, colors mixed."""
    bg = background(g)
    if mode == "m8":
        return _components(g != bg, EIGHT)
    structure = EIGHT if mode == "c8" else None
    return [o for c in np.unique(g) if c != bg for o in _components(g == c, structure)]


def bbox(m):
    r, c = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    return slice(r[0], r[-1] + 1), slice(c[0], c[-1] + 1)


def _union(objs, g):
    out = np.zeros(g.shape, dtype=bool)
    for o in objs:
        out |= o
    return out


def _object_rules(g, mode):
    objs = objects(g, mode)
    if not objs:
        return {}
    boxes = [bbox(o) for o in objs]
    size = [int(o.sum()) for o in objs]
    shape = [o[b].tobytes() + bytes(o[b].shape) for o, b in zip(objs, boxes)]
    h, w = g.shape
    border = [b[0].start == 0 or b[1].start == 0 or b[0].stop == h or b[1].stop == w for b in boxes]
    full = [bool(o[b].all()) for o, b in zip(objs, boxes)]
    counts = [shape.count(s) for s in shape]

    def pick(keep):
        return _union([o for o, k in zip(objs, keep) if k], g)

    def extreme(values, f):
        best = f(values)
        return pick([v == best for v in values])

    rules = {
        "largest": extreme(size, max), "smallest": extreme(size, min),
        "topmost": extreme([b[0].start for b in boxes], min),
        "bottommost": extreme([b[0].stop for b in boxes], max),
        "leftmost": extreme([b[1].start for b in boxes], min),
        "rightmost": extreme([b[1].stop for b in boxes], max),
        "single_cell": pick([s == 1 for s in size]), "multi_cell": pick([s > 1 for s in size]),
        "touching_border": pick(border), "not_touching_border": pick([not b for b in border]),
        "solid_rectangle": pick(full), "not_rectangle": pick([not f for f in full]),
        "odd_shape": pick([c == 1 for c in counts]), "common_shape": extreme(counts, max),
        "not_largest": pick([s != max(size) for s in size]),
    }
    inside = np.zeros(g.shape, dtype=bool)
    for b in boxes:
        inside[b] = True
    rules["box_background"] = inside & (g == background(g))
    return {f"{mode}.{k}": v for k, v in rules.items()}


@lru_cache(maxsize=20000)
def _selections(data, shape):
    g = np.frombuffer(data, dtype=np.int8).reshape(shape)
    bg = background(g)
    fg = g != bg
    out = {"all": np.ones(shape, dtype=bool), "foreground": fg, "background": ~fg}
    for c in range(10):
        out[f"color_{c}"] = g == c
    if fg.any():
        counts = np.bincount(g[fg], minlength=10)
        present = np.flatnonzero(counts)
        out["common_color"] = g == present[counts[present].argmax()]
        out["rare_color"] = g == present[counts[present].argmin()]
    h, w = shape
    holes = [o for o in _components(~fg)
             if not (o[0].any() or o[-1].any() or o[:, 0].any() or o[:, -1].any())]
    out["holes"] = _union(holes, g)
    out["next_to_4"] = binary_dilation(fg) & ~fg
    out["next_to_8"] = binary_dilation(fg, EIGHT) & ~fg
    for mode in ("c4", "c8", "m8"):
        out.update(_object_rules(g, mode))
    return {k: m for k, m in out.items() if m.any()}


def selections(g):
    """All rules that select something on this grid: name -> boolean mask."""
    return _selections(g.tobytes(), g.shape)


def _move(g, m, dr, dc, slide):
    bg, (h, w) = background(g), g.shape
    rest = np.where(m, bg, g)
    r, c = np.nonzero(m)
    steps = 0
    while True:
        nr, nc = r + dr * (steps + 1), c + dc * (steps + 1)
        if nr.min() < 0 or nc.min() < 0 or nr.max() >= h or nc.max() >= w or (rest[nr, nc] != bg).any():
            break
        steps += 1
        if not slide:
            break
    if not steps:
        return g
    out = rest.copy()
    out[r + dr * steps, c + dc * steps] = g[r, c]
    return out


def _slide_each(g, m, dr, dc):
    """Slide every selected object separately, the one nearest the wall first."""
    parts = _components(m, EIGHT)
    parts.sort(key=lambda p: max((r * dr + c * dc) for r, c in np.argwhere(p)), reverse=True)
    for p in parts:
        g = _move(g, p, dr, dc, True)
    return g


def _rays(g, m, directions, through):
    """
    Extend each selected cell's color over background until blocked (or to the border).
    Where rays cross, the nearer source wins within a direction, then the later direction.
    """
    bg, (h, w), out = background(g), g.shape, g.copy()
    r0, c0 = np.nonzero(m)
    for dr, dc in directions:
        r, c, color = r0 + dr, c0 + dc, g[r0, c0]
        done = np.zeros(g.shape, dtype=bool)
        while True:
            keep = (r >= 0) & (r < h) & (c >= 0) & (c < w)
            r, c, color = r[keep], c[keep], color[keep]
            free = g[r, c] == bg
            if not through:
                r, c, color, free = r[free], c[free], color[free], free[free]
            if not len(r):
                break
            new = free & ~done[r, c]
            out[r[new], c[new]] = color[new]
            done[r, c] = True
            r, c = r + dr, c + dc
    return out


def _connect(g, m, color=None):
    """Fill background between consecutive same-colored selected cells in a row or column."""
    bg, out = background(g), g.copy()
    for a, b, sel in ((g, out, m), (g.T, out.T, m.T)):
        for i in range(a.shape[0]):
            js = np.flatnonzero(sel[i])
            for j, k in zip(js[:-1], js[1:]):
                if k > j + 1 and a[i, j] == a[i, k] and (a[i, j + 1:k] == bg).all():
                    b[i, j + 1:k] = a[i, j] if color is None else color
    return out


def _fill_boxes(g, m):
    """Fill the background inside each selected object's box with that object's color."""
    bg, out = background(g), g.copy()
    for p in _components(m, EIGHT):
        b = bbox(p)
        color = np.bincount(g[p]).argmax()
        out[b] = np.where(g[b] == bg, color, g[b])
    return out


def _outline(g, m, color):
    out = g.copy()
    for p in _components(m, EIGHT):
        r, c = bbox(p)
        r0, r1, c0, c1 = r.start - 1, r.stop, c.start - 1, c.stop
        for i in range(max(r0, 0), min(r1 + 1, g.shape[0])):
            for j in range(max(c0, 0), min(c1 + 1, g.shape[1])):
                if i in (r0, r1) or j in (c0, c1):
                    out[i, j] = color
    return out


def _one_cell(g, m):
    colors = np.unique(g[m])
    return np.full((1, 1), colors[0], dtype=np.int8) if len(colors) == 1 else g


# --- whole-grid operations (rule "grid"); None means not applicable -----------------

def _fits(g):
    return g if g is not None and 0 < min(g.shape) and max(g.shape) <= MAX_SIDE else None


def _halves(g, axis):
    """The two halves of a grid, skipping a one-line separator if the side is odd."""
    a = g if axis == 0 else g.T
    n = a.shape[0]
    if n < 2 or (n % 2 and len(np.unique(a[n // 2])) != 1):
        return None
    x, y = a[:n // 2], a[n - n // 2:]
    return (x, y) if axis == 0 else (x.T, y.T)


def _half(axis, i):
    return lambda g: h[i] if (h := _halves(g, axis)) else None


def _combine(axis, f, color):
    def op(g):
        h = _halves(g, axis)
        if not h:
            return None
        bg = background(g)
        return np.where(f(h[0] != bg, h[1] != bg), np.int8(color), np.int8(bg))
    return op


def _overlay(axis, top):
    def op(g):
        h = _halves(g, axis)
        return np.where(h[top] != background(g), h[top], h[1 - top]) if h else None
    return op


def _symmetrize(*maps):
    def op(g):
        bg, out = background(g), g
        for f in maps:
            other = f(out)
            if other.shape != out.shape:
                return None
            out = np.where(out == bg, other, out)
        return out
    return op


def _fractal(g):
    return np.kron(g != background(g), g).astype(np.int8) if max(g.shape) <= 5 else None


def _shrink(g):
    """Drop repeated neighboring rows and columns."""
    keep = np.r_[True, (g[1:] != g[:-1]).any(1)]
    g = g[keep]
    return g[:, np.r_[True, (g[:, 1:] != g[:, :-1]).any(0)]]


def _drop_empty_lines(g):
    fg = g != background(g)
    return g[fg.any(1)][:, fg.any(0)] if fg.any() else None


def grid_operations(colors):
    """Operations on the whole grid, mostly ones that change its size."""
    fh, fv, r2, t = np.fliplr, np.flipud, lambda g: np.rot90(g, 2), np.transpose
    ops = {
        "transpose": t, "shrink": _shrink, "drop_empty_lines": _drop_empty_lines, "fractal": _fractal,
        "mirror_right": lambda g: np.hstack([g, fh(g)]), "mirror_left": lambda g: np.hstack([fh(g), g]),
        "mirror_down": lambda g: np.vstack([g, fv(g)]), "mirror_up": lambda g: np.vstack([fv(g), g]),
        "turn_right": lambda g: np.hstack([g, r2(g)]), "turn_down": lambda g: np.vstack([g, r2(g)]),
        "symmetrize_h": _symmetrize(fh), "symmetrize_v": _symmetrize(fv), "symmetrize_hv": _symmetrize(fh, fv),
        "symmetrize_diagonal": _symmetrize(t), "symmetrize_all": _symmetrize(fh, fv, t),
        "four_rotations": lambda g: np.vstack([np.hstack([g, np.rot90(g, 3)]), np.hstack([np.rot90(g, 1), r2(g)])])
        if g.shape[0] == g.shape[1] else None,
    }
    for k in (2, 3, 4):
        ops[f"scale_{k}"] = lambda g, k=k: np.kron(g, np.ones((k, k), dtype=np.int8))
        ops[f"tile_{k}x{k}"] = lambda g, k=k: np.tile(g, (k, k))
        ops[f"tile_1x{k}"] = lambda g, k=k: np.tile(g, (1, k))
        ops[f"tile_{k}x1"] = lambda g, k=k: np.tile(g, (k, 1))
    for axis, names in ((0, ("top", "bottom")), (1, ("left", "right"))):
        for i, name in enumerate(names):
            ops[f"{name}_half"] = _half(axis, i)
            ops[f"overlay_{name}"] = _overlay(axis, i)
        for name, f in {"and": np.logical_and, "or": np.logical_or, "xor": np.logical_xor,
                        "nor": lambda a, b: ~(a | b), "first_only": lambda a, b: a & ~b,
                        "second_only": lambda a, b: b & ~a}.items():
            for c in colors:
                ops[f"halves{axis}_{name}_{c}"] = _combine(axis, f, c)
    return ops


# --- coloring every object by one of its properties ---------------------------------

@lru_cache(maxsize=20000)
def _properties(data, shape, mode):
    g = np.frombuffer(data, dtype=np.int8).reshape(shape)
    objs = objects(g, mode)
    if not objs or len(objs) > 60:
        return []
    out = []
    for o in objs:
        b = bbox(o)
        cut = o[b]
        views = [np.rot90(v, k) for v in (cut, cut.T) for k in range(4)]
        out.append({
            "size": int(o.sum()), "height": cut.shape[0], "width": cut.shape[1],
            "holes": label(~np.pad(cut, 1))[1] - 1, "color": int(np.bincount(g[o]).argmax()),
            "touches_border": int(b[0].start == 0 or b[1].start == 0 or b[0].stop == shape[0] or b[1].stop == shape[1]),
            "solid": int(cut.all()), "symmetric": int((cut == cut[:, ::-1]).all() or (cut == cut[::-1]).all()),
            "shape": zlib.crc32(min(np.packbits(v).tobytes() + bytes(v.shape) for v in views)),
            "_top": b[0].start, "_left": b[1].start,
        })
    for name, source, sign in (("size_rank", "size", -1), ("size_rank_up", "size", 1),
                               ("top_rank", "_top", 1), ("left_rank", "_left", 1)):
        order = sorted({sign * p[source] for p in out})
        for p in out:
            p[name] = order.index(sign * p[source])
    shapes = [p["shape"] for p in out]
    for p in out:
        p["shape_count"] = shapes.count(p["shape"])
    return list(zip(objs, out))


PROPERTIES = ("size", "size_rank", "size_rank_up", "height", "width", "holes", "color", "touches_border", "solid",
              "symmetric", "shape", "shape_count", "top_rank", "left_rank")
OBJECT_MODES = ("c4", "c8", "m8")


def properties(g, mode):
    """[(mask, {property: value})] for every object of the grid."""
    return _properties(g.tobytes(), g.shape, mode)


def paint_by(g, rule, table):
    """Paint every object with the color that `table` gives for its property."""
    if rule == "cell_color":
        out = g.copy()
        for a, b in table.items():
            out[g == a] = b
        return out
    mode, name = rule.split(".")
    out = g.copy()
    for o, p in properties(g, mode):
        if p[name] in table:
            out[o] = table[p[name]]
    return out


def fit_paint_by(grids, targets):
    """
    Tables property value -> color that are consistent with all demonstrations.
    Every object must have a single color in the target.
    """
    if any(g.shape != t.shape for g, t in zip(grids, targets)):
        return
    table = {}
    if all(table.setdefault(int(a), int(b)) == b for g, t in zip(grids, targets) for a, b in zip(g.flat, t.flat)):
        yield "cell_color", table
    for mode in OBJECT_MODES:
        pairs = []
        for g, t in zip(grids, targets):
            for o, p in properties(g, mode):
                colors = np.unique(t[o])
                if len(colors) != 1:
                    pairs = None
                    break
                pairs.append((p, int(colors[0])))
            if pairs is None:
                break
        if not pairs:
            continue
        for name in PROPERTIES:
            table = {}
            if all(table.setdefault(p[name], c) == c for p, c in pairs):
                yield f"{mode}.{name}", table


def table_name(table):
    return "paint_by[" + ",".join(f"{k}:{v}" for k, v in sorted(table.items())) + "]"


@lru_cache(maxsize=None)
def _parse_table(op):
    return {int(k): int(v) for k, v in (x.split(":") for x in op[len("paint_by["):-1].split(","))}


STRAIGHT = {"h": ((0, 1), (0, -1)), "v": ((1, 0), (-1, 0))}
RAYS = {"up": ((-1, 0),), "down": ((1, 0),), "left": ((0, -1),), "right": ((0, 1),), **STRAIGHT,
        "cross": STRAIGHT["h"] + STRAIGHT["v"], "diagonal": ((1, 1), (1, -1), (-1, 1), (-1, -1))}
DIRECTIONS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
WHOLE = {
    "rotate_90": lambda g: np.rot90(g, 1), "rotate_270": lambda g: np.rot90(g, 3),
    "rotate_180": lambda g: np.rot90(g, 2), "flip_h": np.fliplr, "flip_v": np.flipud,
}


def _transform_box(f):
    def op(g, m):
        b = bbox(m)
        out = g.copy()
        new = f(g[b])
        if new.shape != g[b].shape:
            return g
        out[b] = new
        return out
    return op


def operations(colors):
    """Operations that take a selection: name -> f(grid, mask)."""
    ops = {f"paint_{c}": (lambda g, m, c=c: np.where(m, np.int8(c), g)) for c in colors}
    for d, (dr, dc) in DIRECTIONS.items():
        ops[f"move_{d}"] = lambda g, m, dr=dr, dc=dc: _move(g, m, dr, dc, False)
        ops[f"slide_{d}"] = lambda g, m, dr=dr, dc=dc: _move(g, m, dr, dc, True)
        ops[f"slide_each_{d}"] = lambda g, m, dr=dr, dc=dc: _slide_each(g, m, dr, dc)
    for name, ds in RAYS.items():
        ops[f"ray_{name}"] = lambda g, m, ds=ds: _rays(g, m, ds, False)
        ops[f"ray_through_{name}"] = lambda g, m, ds=ds: _rays(g, m, ds, True)
    ops["connect"] = _connect
    ops["fill_boxes"] = _fill_boxes
    ops["one_cell"] = _one_cell
    for c in colors:
        ops[f"connect_{c}"] = lambda g, m, c=c: _connect(g, m, c)
        ops[f"outline_{c}"] = lambda g, m, c=c: _outline(g, m, c)
        ops[f"ring_{c}"] = lambda g, m, c=c: np.where(binary_dilation(m, EIGHT) & (g == background(g)) & ~m, np.int8(c), g)
    for name, f in WHOLE.items():
        ops[f"{name}"] = _transform_box(f)
    ops["crop"] = lambda g, m: g[bbox(m)]
    ops["crop_only"] = lambda g, m: np.where(m, g, np.int8(background(g)))[bbox(m)]
    return ops


def allowed(op, rule):
    """Which rules make sense for which operation."""
    if op.startswith("paint"):
        return True
    if op.startswith(("move", "slide", "ray", "connect", "fill_boxes", "outline", "ring")):
        return rule not in ("all", "background", "holes", "next_to_4", "next_to_8") and not rule.endswith("box_background")
    if op == "crop_only":
        return rule not in ("all", "background", "foreground", "holes", "next_to_4", "next_to_8") and not rule.endswith("box_background")
    if op == "crop":
        return rule not in ("all", "next_to_4", "next_to_8") and not rule.endswith("box_background")
    return rule not in ("background", "next_to_4", "next_to_8") and not rule.endswith("box_background")


def apply(g, op, rule, ops):
    """Run one action. A rule that selects nothing leaves the grid unchanged."""
    if op.startswith("paint_by["):
        return to_grid(paint_by(g, rule, _parse_table(op)))
    if rule == "grid":
        new = _fits(GRID_OPERATIONS[op](g))
        return g if new is None else to_grid(np.ascontiguousarray(new))
    if op in WHOLE and rule == "all":
        return to_grid(np.ascontiguousarray(WHOLE[op](g)))
    m = selections(g).get(rule)
    if m is None:
        return g
    return to_grid(np.ascontiguousarray(ops[op](g, m)))


GRID_OPERATIONS = grid_operations(range(10))


def run(g, program, ops=None):
    ops = ops or operations(range(10))
    g = to_grid(g)
    for op, rule in program:
        g = apply(g, op, rule, ops)
    return g
