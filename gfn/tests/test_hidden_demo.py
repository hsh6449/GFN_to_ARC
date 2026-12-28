import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import hidden_demo as H


def test_vote_and_single_programs():
    a, b = np.zeros((2, 2), dtype=np.int8), np.ones((2, 2), dtype=np.int8)
    rows = [([("paint_by[1:2,2:3]", "c4.size")], [a], 1.0), ([("crop", "c4.largest")], [b], 1.0), ([("crop", "all")], [b], 1.0)]
    out = H.summarize(rows, [(None, b)])
    assert out["votes"] == [1.0, 2.0] and out["correct"] == 1
    assert out["first"] == 0 and out["simplest"] == 1
    assert H.summarize([], [(None, b)])["correct"] is None


def test_hidden_demos_are_never_visible():
    for v in H.conditions([0] * 4, 7):
        assert 0 < len(v) < 4
    assert (0, 1, 2) in H.conditions([0] * 4, 7) and (3,) in H.conditions([0] * 4, 7)
    assert H.conditions([0] * 2, 7) == [(0,), (1,)]


def test_exact_finds_ambiguity_with_one_demo():
    # With one demo "largest" and "topmost" agree; the hidden demo tells them apart
    one = np.zeros((6, 6), dtype=int); one[0:2, 0:2] = 3; one[4, 4] = 3
    two = np.zeros((6, 6), dtype=int); two[0, 0] = 3; two[3:5, 3:5] = 3
    paint = lambda g: H.R.run(g, [("paint_5", "c4.largest")])
    found = H.RS.solutions([(one, paint(one))], [two], 1)
    out = H.summarize([(p, f, 1.0) for p, f in found], [(two, paint(two))])
    assert len(out["votes"]) > 1 and out["correct"] is not None
