"""
Task-conditioned GFlowNet over the rule-based actions in rules.py.

A trajectory is a program of at most MAX_LEN actions, applied to all demonstrations at
once. It ends when every demonstration is solved, when an action changes nothing, or at
MAX_LEN. The state is the program prefix, so every state has one parent and P_B = 1.

    P(action | s) = P(family | s) * P(color | family, s) * P(rule | family, color, s)

Colors and rules are scored from what they select on the current grids and how that
relates to the targets, so the policy can be used on tasks it was not trained on.
Only demonstrations are visible to the policy and to the reward.
"""
import math
from functools import lru_cache

import numpy as np
import torch
from torch import nn

import rules as R

MAX_LEN = 2
LOG_REWARD_PER_STEP = -5.0  # shorter programs are preferred
LOG_REWARD_FAIL = -25.0  # about 16M failing programs must weigh less than one solution

OPS = {**R.operations(range(10)), **R.GRID_OPERATIONS}
PAINT_BY = "paint_by"


def split_op(op):
    """'paint_3' -> ('paint_c', 3); 'rotate_90' -> ('rotate_90', None)."""
    if op.startswith("paint_by"):
        return PAINT_BY, None
    head, _, tail = op.rpartition("_")
    if tail.isdigit() and head.startswith(("paint", "connect", "outline", "ring", "halves")):
        return head + "_c", int(tail)
    return op, None


def join_op(family, color):
    return family if color is None else f"{family[:-2]}_{color}"


FAMILIES = list(dict.fromkeys([split_op(op)[0] for op in OPS] + [PAINT_BY]))
FAMILY_ID = {f: i for i, f in enumerate(FAMILIES)}
COLORED = np.array([f.endswith("_c") for f in FAMILIES])

_probe = R.to_grid([[0, 0, 0, 0, 0], [0, 1, 1, 1, 0], [0, 1, 0, 1, 0], [0, 1, 1, 1, 0], [0, 0, 0, 0, 2]])
SELECTIONS = list(dict.fromkeys([r for r in R.selections(_probe) if not r.startswith("color_")]
                                + [f"color_{c}" for c in range(10)]
                                + [f"{m}.{n.split('.')[1]}" for m in R.OBJECT_MODES for n in R.selections(_probe) if n.startswith("c4.")]
                                + [f"{m}.{n}" for m in R.OBJECT_MODES for n in ("common_shape", "odd_shape", "box_background", "not_largest",
                                                                                 "not_touching_border", "touching_border", "single_cell",
                                                                                 "multi_cell", "solid_rectangle", "not_rectangle")]))
TABLES = [f"by:{m}.{p}" for m in R.OBJECT_MODES for p in R.PROPERTIES] + ["by:cell_color"]
RULES = SELECTIONS + TABLES + ["grid"]
RULE_ID = {r: i for i, r in enumerate(RULES)}
RULE_COLOR = np.array([int(r[6:]) if r.startswith("color_") else -1 for r in RULES])


def _allowed():
    out = np.zeros((len(FAMILIES), len(RULES)), dtype=bool)
    for i, f in enumerate(FAMILIES):
        op = join_op(f, 0 if f.endswith("_c") else None)
        for j, r in enumerate(RULES):
            if f == PAINT_BY:
                out[i, j] = r.startswith("by:")
            elif op in R.GRID_OPERATIONS:
                out[i, j] = r == "grid"
            else:
                out[i, j] = r in SELECTIONS and R.allowed(op, r)
    return out


ALLOWED = _allowed()


def _rule_parts():
    names, modes = [], []
    for r in RULES:
        if r.startswith("color_"):
            r = "color"
        prefix, body = ("by:", r[3:]) if r.startswith("by:") else ("", r)
        mode, _, name = body.rpartition(".")
        names.append(prefix + name)
        modes.append(mode)
    n, m = sorted(set(names)), sorted(set(modes))
    return [n.index(x) for x in names], len(n), [m.index(x) for x in modes], len(m)


# --- features ----------------------------------------------------------------------

DIRECTION = False  # add where the changes lie (see set_direction)


def set_direction(on):
    """Turn the direction features on or off. Call before creating tasks and policies."""
    global DIRECTION
    DIRECTION = on


def _signed(v):
    return [max(-v, 0.0), max(v, 0.0)]


def _direction_features(g, t):
    """Up/down/left/right shift of the content, and from cells that were erased to cells that were filled."""
    if g.shape != t.shape or not (g != t).any():
        return [0.0] * 8
    fg, ft = g != R.background(g), t != R.background(g)
    out = []
    for a, b in ((fg, ft), (fg & ~ft if (fg & ~ft).any() else fg, ft & ~fg)):
        if a.any() and b.any():
            d = (np.argwhere(b).mean(0) - np.argwhere(a).mean(0)) / g.shape
            out += _signed(d[0]) + _signed(d[1])
        else:
            out += [0.0] * 4
    return out


RATIOS = (1 / 4, 1 / 3, 1 / 2, 1, 2, 3, 4)


def _side(a, b):
    """Relation of an output side b to an input side a."""
    return [float(abs(b / a - r) < 1e-9) for r in RATIOS] + [float(a % 2 == 1 and b == a // 2), float(b < a), float(b > a), b / 30]


def _state_features(g, t):
    same = g.shape == t.shape
    bg = R.background(g)
    d = (g != t) if same else np.zeros(g.shape, dtype=bool)
    cg, ct = np.bincount(g.ravel(), minlength=10), np.bincount(t.ravel(), minlength=10)
    f = [float(same), float(t.shape == g.shape[::-1]), float(t.shape == (1, 1)), float(g.shape[0] == g.shape[1])]
    f += _side(g.shape[0], t.shape[0]) + _side(g.shape[1], t.shape[1])
    f += [float(d.mean()), float(same and d.any() and (g[d] == bg).all()), float(same and d.any() and (t[d] == bg).all()),
          float(np.array_equal(cg, ct)), (cg > 0).sum() / 10, (ct > 0).sum() / 10, float(((ct > 0) & (cg == 0)).sum()) / 3,
          float((g == bg).mean()), float((t == bg).mean())]
    for x in (g, t):
        f += [float(np.array_equal(x, x[:, ::-1])), float(np.array_equal(x, x[::-1])),
              float(x.shape[0] == x.shape[1] and np.array_equal(x, x.T))]
    f += [math.log1p(len(R.objects(g, m))) / 4 for m in R.OBJECT_MODES]
    if DIRECTION:
        f += _direction_features(g, t)
    return f


def _color_features(g, t):
    same = g.shape == t.shape
    cg, ct = np.bincount(g.ravel(), minlength=10), np.bincount(t.ravel(), minlength=10)
    out = np.zeros((10, 9), dtype=np.float32)
    out[:, 0], out[:, 1] = cg / g.size, ct / t.size
    out[:, 2], out[:, 3], out[:, 4] = cg > 0, ct > 0, (ct > 0) & (cg == 0)
    if same and (d := g != t).any():
        out[:, 5] = np.bincount(t[d], minlength=10) / d.sum()
        out[:, 6] = np.bincount(g[d], minlength=10) / d.sum()
    out[0, 7] = 1
    out[R.background(g), 8] = 1
    return out


N_RULE_FEATURES = 12


def n_rule_features():
    return N_RULE_FEATURES + 4 * DIRECTION


def _rule_features(g, t):
    """Per selection rule: features (R, F), target color shares inside the mask (R, 10), present (R,)."""
    n = len(RULES)
    f, share, present = np.zeros((n, n_rule_features()), np.float32), np.zeros((n, 10), np.float32), np.zeros(n, bool)
    same = g.shape == t.shape
    sel = R.selections(g)
    ids = np.array([RULE_ID[r] for r in sel])
    M = np.stack(list(sel.values())).reshape(len(ids), -1).astype(np.float32)
    size = M.sum(1)
    present[ids] = True
    fg = (g != R.background(g)).ravel()
    f[ids, 0] = 1
    f[ids, 1] = size / g.size
    f[ids, 2] = M @ fg / size
    if same:
        d = (g != t).ravel().astype(np.float32)
        hit = M @ d
        if d.sum():
            f[ids, 3] = hit / d.sum()
            f[ids, 4] = hit / size
            f[ids, 5] = (hit == d.sum()) & (hit == size)
        onehot = np.eye(10, dtype=np.float32)[t.ravel()]
        s = M @ onehot / size[:, None]
        share[ids] = s
        f[ids, 6] = s.max(1) == 1
    if DIRECTION and same and (g != t).any():
        rows, cols = np.nonzero(g != t)
    else:
        rows = None
    for i, m in zip(ids, sel.values()):
        r, c = R.bbox(m)
        h, w = r.stop - r.start, c.stop - c.start
        f[i, 7] = (h, w) == t.shape
        f[i, 8] = (h, w) == g.shape
        f[i, 9] = h * w / g.size
        if rows is not None:  # share of the changed cells on each side of the selection
            f[i, 12:16] = (rows < r.start).mean(), (rows >= r.stop).mean(), (cols < c.start).mean(), (cols >= c.stop).mean()
    return f, share, present


class State:
    """Demonstration grids after a program prefix, with everything the policy needs."""

    def __init__(self, grids, targets, step):
        self.grids, self.targets, self.step = grids, targets, step
        n = len(grids)
        s = np.array([_state_features(g, t) for g, t in zip(grids, targets)], dtype=np.float32)
        c = np.stack([_color_features(g, t) for g, t in zip(grids, targets)])
        parts = [_rule_features(g, t) for g, t in zip(grids, targets)]
        rf, share, present = (np.stack(x) for x in zip(*parts))
        k = np.maximum(present.sum(0), 1)[:, None]
        self.rule = rf.sum(0) / k
        self.rule[:, 0] = present.mean(0)
        self.share = np.concatenate([share.sum(0) / k, np.where(present[:, :, None], share, 1).min(0) * present.any(0)[:, None]], 1)
        self.color = np.concatenate([c.mean(0), c.min(0)], 1)
        self.tables = {"by:" + r: table for r, table in R.fit_paint_by(grids, targets)}
        rule_mask = present.any(0)
        for r, table in self.tables.items():
            i = RULE_ID[r]
            rule_mask[i] = True
            n_obj = 1 if r == "by:cell_color" else sum(len(R.properties(g, r[3:].split(".")[0])) for g in grids)
            self.rule[i, 10] = len(table) / 10
            self.rule[i, 11] = len(table) / max(n_obj, 1)
        rule_mask[RULE_ID["grid"]] = True
        self.rule_mask = rule_mask
        self.color_mask = np.zeros(10, dtype=bool)
        for t in targets:
            self.color_mask[np.unique(t)] = True
        self.family_mask = (ALLOWED & rule_mask).any(1)
        extra = [step / MAX_LEN, n / 5, len(self.tables) / 20, float("by:cell_color" in self.tables)]
        self.state = np.concatenate([s.mean(0), s.min(0), extra]).astype(np.float32)
        self.rule, self.share, self.color = (x.astype(np.float32) for x in (self.rule, self.share, self.color))

    def n_actions(self):
        """Size of the flat masked action space."""
        per_family = (ALLOWED & self.rule_mask).sum(1) * np.where(COLORED, self.color_mask.sum(), 1)
        return int(per_family.sum())

    def named(self, action):
        """(family, color, rule) ids -> the (op, rule) names used by rules.apply."""
        f, c, r = action
        if FAMILIES[f] == PAINT_BY:
            return R.table_name(self.tables[RULES[r]]), RULES[r][3:]
        return join_op(FAMILIES[f], c if COLORED[f] else None), RULES[r]


def encode(op, rule):
    """(op, rule) names -> (family, color, rule) ids. Color is 0 where it is not used."""
    family, color = split_op(op)
    return FAMILY_ID[family], color or 0, RULE_ID["by:" + rule if family == PAINT_BY else rule]


class Task:
    def __init__(self, train, cache=3000):
        self.cache = cache
        self.targets = [R.to_grid(o) for _, o in train]
        self.start = State([R.to_grid(i) for i, _ in train], self.targets, 0)
        self._states = {}  # grids -> State, since many actions lead to the same grids
        self._next = lru_cache(maxsize=cache)(self._step)

    def _step(self, action):
        s = self.start
        op, rule = s.named(action)
        return self.result(s, [R.apply(g, op, rule, OPS) for g in s.grids])

    def result(self, s, grids):
        """(next state or None, log reward or None)"""
        same = lambda a, b: a.shape == b.shape and np.array_equal(a, b)
        if all(same(g, t) for g, t in zip(grids, self.targets)):
            return None, LOG_REWARD_PER_STEP * s.step
        if s.step + 1 == MAX_LEN or all(same(g, h) for g, h in zip(grids, s.grids)):
            return None, LOG_REWARD_FAIL
        k = tuple((g.shape, g.tobytes()) for g in grids)
        if k not in self._states:
            if len(self._states) >= self.cache / 2:
                self._states.clear()
            self._states[k] = State(grids, self.targets, s.step + 1)
        return self._states[k], None

    def allows(self, program):
        """Whether the policy can produce this program and it solves the task."""
        s = self.start
        for i, (f, c, r) in enumerate(program):
            if s is None or not (ALLOWED[f, r] and s.rule_mask[r] and (s.color_mask[c] or not COLORED[f])):
                return False
            s, reward = self.step(s, (f, c, r))
        return s is None and reward == LOG_REWARD_PER_STEP * (len(program) - 1)

    def step(self, s, action):
        if s is self.start:
            return self._next(action)
        op, rule = s.named(action)
        return self.result(s, [R.apply(g, op, rule, OPS) for g in s.grids])


# --- policy ------------------------------------------------------------------------

def _mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.LeakyReLU(), nn.Linear(h, h), nn.LeakyReLU(), nn.Linear(h, o))


class Policy(nn.Module):
    def __init__(self, example, hidden=128, emb=24):
        super().__init__()
        names, n_names, modes, n_modes = _rule_parts()
        self.register_buffer("rule_name", torch.tensor(names))
        self.register_buffer("rule_mode", torch.tensor(modes))
        self.register_buffer("allowed", torch.tensor(ALLOWED))
        self.register_buffer("colored", torch.tensor(COLORED))
        self.register_buffer("rule_color", torch.tensor(RULE_COLOR))
        nc = example.color.shape[1]
        self.trunk = nn.Sequential(nn.Linear(len(example.state), hidden), nn.LeakyReLU(), nn.Linear(hidden, hidden), nn.LeakyReLU())
        self.family = nn.Linear(hidden, len(FAMILIES))
        self.family_emb = nn.Embedding(len(FAMILIES), emb)
        self.name_emb = nn.Embedding(n_names, emb)
        self.mode_emb = nn.Embedding(n_modes, emb)
        self.color = _mlp(hidden + emb + nc, hidden // 2, 1)
        self.rule = _mlp(hidden + 2 * emb + example.rule.shape[1] + 2 + nc, hidden // 2, 1)
        self.log_z = _mlp(len(example.state), hidden, 1)

    @staticmethod
    def batch(states):
        t = lambda k: torch.from_numpy(np.stack([getattr(s, k) for s in states]))
        return {k: t(k) for k in ("state", "color", "rule", "share", "rule_mask", "color_mask", "family_mask")}

    def family_logits(self, b):
        h = self.trunk(b["state"])
        return h, self.family(h).masked_fill(~b["family_mask"], -torch.inf)

    def color_logits(self, b, h, f):
        x = torch.cat([h, self.family_emb(f)], 1)[:, None].expand(-1, 10, -1)
        return self.color(torch.cat([x, b["color"]], 2)).squeeze(2).masked_fill(~b["color_mask"], -torch.inf)

    def rule_logits(self, b, h, f, c):
        n, k = len(f), len(RULES)
        x = torch.cat([h, self.family_emb(f)], 1)[:, None].expand(-1, k, -1)
        e = (self.name_emb(self.rule_name) + self.mode_emb(self.rule_mode))[None].expand(n, -1, -1)
        rows = torch.arange(n)
        share = torch.stack([b["share"][rows, :, c], b["share"][rows, :, c + 10]], 2) * self.colored[f][:, None, None]
        own = b["color"][:, self.rule_color.clamp(min=0)] * (self.rule_color >= 0)[None, :, None]
        logits = self.rule(torch.cat([x, e, b["rule"], share, own], 2)).squeeze(2)
        return logits.masked_fill(~(self.allowed[f] & b["rule_mask"]), -torch.inf)

    def act(self, states, actions=None, explore=0.0):
        """Sample actions (or score the given ones). Returns actions and exact log-probabilities."""
        b = self.batch(states)
        given = torch.tensor(actions) if actions is not None else None

        def choose(logits, i):
            logp = logits.log_softmax(1)
            if given is not None:
                a = given[:, i]
            else:
                p = logp.detach().exp()
                valid = (logits > -torch.inf).float()
                a = torch.multinomial((1 - explore) * p + explore * valid / valid.sum(1, keepdim=True), 1)[:, 0]
            return a, logp.gather(1, a[:, None])[:, 0]

        h, logits = self.family_logits(b)
        f, lf = choose(logits, 0)
        c, lc = choose(self.color_logits(b, h, f), 1) if self.colored[f].any() else (torch.zeros_like(f), 0.0)
        colored = self.colored[f]
        c = torch.where(colored, c, 0)
        lc = torch.where(colored, lc, 0.0)
        r, lr = choose(self.rule_logits(b, h, f, c), 2)
        return [tuple(x) for x in torch.stack([f, c, r], 1).tolist()], lf + lc + lr


def rollout(policy, tasks, programs=None, explore=0.0):
    """
    One trajectory per task; with `programs` the given actions are followed instead.
    Returns programs, summed log P_F and log rewards.
    """
    n = len(tasks)
    states, out = [t.start for t in tasks], [[] for _ in tasks]
    log_pf, log_r = torch.zeros(n), torch.zeros(n)
    live = list(range(n))
    for step in range(MAX_LEN):
        given = [programs[i][step] for i in live] if programs is not None else None
        actions, lp = policy.act([states[i] for i in live], given, explore)
        log_pf = log_pf.index_add(0, torch.tensor(live), lp)
        still = []
        for i, a in zip(live, actions):
            out[i].append(a)
            states[i], reward = tasks[i].step(states[i], a)
            if reward is None:
                still.append(i)
            else:
                log_r[i] = reward
        live = still
        if not live:
            break
    return out, log_pf, log_r


def tb_loss(policy, tasks, log_pf, log_r):
    log_z = policy.log_z(torch.from_numpy(np.stack([t.start.state for t in tasks]))).squeeze(1)
    return (log_z + log_pf - log_r) ** 2


def program_log_probs(policy, task, programs, chunk=256):
    """Exact log-probability of each program (given as id triples) under the policy."""
    with torch.no_grad():
        return torch.cat([rollout(policy, [task] * len(p), p)[1] for p in
                          (programs[i:i + chunk] for i in range(0, len(programs), chunk))])
