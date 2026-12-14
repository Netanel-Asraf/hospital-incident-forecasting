import copy

import numpy as np
import pytest

from hif.sim.rules import RuleError, contribution, effect, load_rules, rules_markdown, validate


@pytest.fixture(scope="module")
def data():
    return load_rules()


def rule(data, rid):
    return next(r for r in data["rules"] if r["id"] == rid)


def test_rules_load_and_validate(data):
    assert len(data["rules"]) >= 20
    assert data["open_questions"]


def test_u_shapes_are_low_in_the_middle(data):
    for rid in ("R6", "R10", "R23"):
        r = rule(data, rid)
        xs = [p[0] for p in r["points"]]
        lo, hi = xs[0], xs[-1]
        mid = r["points"][1][0]
        e = effect(r, [lo, mid, hi])
        assert e[1] < e[0] and e[1] < e[2], rid


def test_inverse_u_is_high_in_the_middle(data):
    r = rule(data, "R3")
    e = effect(r, [0, 2, 5])
    assert e[1] > e[0] and e[1] > e[2]


def test_age_below_16_is_ignored(data):
    for rid in ("R7", "R14"):
        r = rule(data, rid)
        assert effect(r, [10])[0] == 0.0
        assert effect(r, [16])[0] > effect(r, [60])[0]


def test_directions(data):
    assert effect(rule(data, "R1"), [0.9])[0] > effect(rule(data, "R1"), [0.1])[0]      # crowding up
    assert effect(rule(data, "R9"), [1])[0] > effect(rule(data, "R9"), [100])[0]        # long stay down
    assert effect(rule(data, "R22"), [0])[0] > effect(rule(data, "R22"), [1])[0]        # threat down
    days = effect(rule(data, "R20"), ["sun", "mon", "tue", "wed", "thu"])
    assert np.all(np.diff(days) < 0)                                                     # Sunday peak, falling
    roles = effect(rule(data, "R17"), ["reception", "technical", "nursing", "resident", "specialist"])
    assert np.all(np.diff(roles) < 0)                                                    # lower rank, more


def test_strength_scales_contribution(data):
    strong, weak = rule(data, "R14"), rule(data, "R7")        # escort age strong, patient age weak
    assert contribution(strong, [16], data)[0] > contribution(weak, [16], data)[0]


def test_bad_rules_are_rejected(data):
    bad = copy.deepcopy(data)
    bad["rules"][0]["points"] = [[1, 0.0], [0, 1.0]]
    with pytest.raises(RuleError):
        validate(bad)
    bad = copy.deepcopy(data)
    bad["rules"][0]["level"] = "nowhere"
    with pytest.raises(RuleError):
        validate(bad)


def test_rules_render(data):
    md = rules_markdown()
    assert "R1" in md and "Open questions" in md
