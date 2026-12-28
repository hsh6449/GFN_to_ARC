import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import pick_example as E


def grid(big, small):
    g = np.zeros((7, 7), dtype=int)
    g[big[0]:big[0] + 2, big[1]:big[1] + 2] = 3
    g[small] = 3
    return E.R.to_grid(g)


def test_disagreement_picks_the_input_that_settles_the_rule():
    label = lambda g: (g, E.R.run(g, [("paint_5", "c4.largest")]))
    start = label(grid((0, 0), (5, 5)))  # largest = topmost = leftmost here
    same = [label(grid((0, c), (5, 6))) for c in (0, 1, 2)]  # tells nothing new about top against large
    pool = same + [label(grid((4, 4), (0, 0)))]
    held = [label(grid((3, 3), (0, 1))), label(grid((4, 2), (1, 0)))]
    out = E.episode(E.Exact(), start, pool, held, 1, 4, random.Random(0))
    assert out["disagreement"] > 0
    assert all(c[1][0] == 1 for c in out["disagree"])
    assert np.mean([c[1][0] for c in out["disagree"]]) >= np.mean([c[1][0] for c in out["random"]])


def test_settled_needs_every_rule_to_be_right():
    g = grid((0, 0), (5, 5))
    held = [(g, E.R.run(g, [("flip_h", "all")]))]
    assert E.evaluate([[("flip_h", "all")]] * 3, held) == [1.0, 1.0, 3, 1.0]
    acc, settled, n, share = E.evaluate([[("flip_h", "all")]] * 2 + [[("paint_5", "all")]], held)
    assert acc == 1 and settled == 0 and n == 3 and abs(share - 2 / 3) < 1e-9
    assert E.evaluate([], held) == [0.0, 0.0, 0, 0.0]


def test_votes_and_entropy():
    g = grid((0, 0), (5, 5))
    v = E.votes([[("flip_h", "all")], [("flip_h", "all")], [("flip_v", "all")]], g)
    assert sorted(v.values()) == [1, 2]
    assert E.entropy({1: 5}) == 0 and E.entropy({1: 1, 2: 1}) > E.entropy({1: 3, 2: 1}) and E.entropy({}) == 0
