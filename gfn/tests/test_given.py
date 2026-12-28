import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import train_rule_gfn as T

PROGRAMS = [[("paint_by[1:2,2:3]", "c4.size")], [("crop", "c4.largest")], [("crop", "all")]]


def test_given_solutions():
    assert T.pick_given(5, PROGRAMS, "all") == [0, 1, 2]
    assert T.pick_given(5, PROGRAMS, "simplest") == [2]
    one = [T.pick_given(i, PROGRAMS, "random") for i in range(40)]
    assert one == [T.pick_given(i, PROGRAMS, "random") for i in range(40)]
    assert {k for o in one for k in o} == {0, 1, 2}
