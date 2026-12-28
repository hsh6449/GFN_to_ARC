import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import numpy as np

import rule_search as S
import rules as R

G = R.to_grid([[1, 1, 0, 0, 0],
               [1, 1, 0, 2, 0],
               [0, 0, 0, 0, 0],
               [3, 3, 3, 0, 0],
               [3, 0, 3, 0, 0],
               [3, 3, 3, 0, 0]])


def cells(rule):
    return {tuple(map(int, x)) for x in np.argwhere(R.selections(G)[rule])}


def test_object_rules():
    assert cells("c4.smallest") == cells("c4.single_cell") == {(1, 3)}
    assert len(cells("c4.largest")) == 8 and all(G[p] == 3 for p in cells("c4.largest"))
    assert cells("holes") == {(4, 1)}
    assert cells("c4.not_touching_border") == {(1, 3)}
    assert cells("c4.solid_rectangle") == cells("color_1") | cells("color_2")


def test_operations():
    assert R.run(G, [("move_down", "color_2")])[2, 3] == 2
    slid = R.run(G, [("slide_down", "color_1")])
    assert (slid[1:3, :2] == 1).all() and (slid[0, :2] == 0).all()  # stops above color 3
    assert np.array_equal(R.run(G, [("move_up", "color_1")]), G)  # blocked by the border
    assert R.run(G, [("crop", "c4.largest")]).shape == (3, 3)
    assert R.run(G, [("rotate_90", "all")]).shape == (5, 6)
    assert np.array_equal(R.run(G, [("flip_h", "all")]), np.fliplr(G))


def test_search_finds_rule_that_transfers():
    program = [("paint_5", "c4.largest"), ("flip_v", "all")]
    rng = np.random.default_rng(0)
    grids = [rng.choice([0, 0, 0, 1, 2], size=(6, 7)) for _ in range(4)]
    pairs = [(g, R.run(g, program)) for g in grids]
    found, depth, _ = S.search(pairs[:3], [pairs[3][0]], 2, 10 ** 9)
    assert found and depth <= 2
    for p, _ in found:  # reported programs really solve the demonstrations
        assert all(S.same(R.run(i, p), o) for i, o in pairs[:3])
    assert any(S.same(f[0], pairs[3][1]) for _, f in found)


def test_lines_and_copies():
    g = R.to_grid([[0, 0, 0, 0], [0, 4, 0, 0], [0, 0, 0, 0], [0, 4, 0, 3]])
    ray = R.run(g, [("ray_up", "color_3")])
    assert (ray[:, 3] == 3).all() and (ray != g).sum() == 3
    assert R.run(g, [("connect", "color_4")])[2, 1] == 4
    assert (R.run(g, [("ray_h", "color_3")])[3] == [0, 4, 3, 3]).all()  # blocked by color 4
    assert R.run(g, [("tile_2x2", "grid")]).shape == (8, 8)
    assert R.run(g, [("scale_3", "grid")]).shape == (12, 12)
    assert np.array_equal(R.run(np.tile(g, (8, 1)), [("tile_2x2", "grid")]), np.tile(g, (8, 1)))  # over 30x30


def test_halves():
    g = R.to_grid([[1, 0, 5, 1, 1], [0, 0, 5, 0, 1]])
    assert np.array_equal(R.run(g, [("halves1_and_2", "grid")]), [[2, 0], [0, 0]])
    assert np.array_equal(R.run(g, [("halves1_xor_2", "grid")]), [[0, 2], [0, 2]])


def test_paint_by_is_fitted_on_demos_and_transfers():
    a = R.to_grid([[5, 5, 5, 0, 5], [0, 0, 0, 0, 0], [5, 5, 0, 0, 0]])
    b = R.to_grid([[5, 0, 5, 5, 0], [5, 0, 0, 0, 0], [5, 0, 5, 0, 0], [5, 0, 0, 0, 0]])
    target = R.run(a, [("paint_by[0:1,1:2,2:3]", "c4.size_rank")])
    assert target[0, 0] == 1 and target[2, 0] == 2 and target[0, 4] == 3
    fits = dict(R.fit_paint_by([a], [target]))
    assert fits["c4.size_rank"] == {0: 1, 1: 2, 2: 3}
    out = R.run(b, [(R.table_name(fits["c4.size_rank"]), "c4.size_rank")])
    assert out[0, 0] == 1 and out[0, 2] == 2 and out[2, 2] == 3
