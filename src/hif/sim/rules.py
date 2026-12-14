"""Violence rules for the record-level generator (configs/rules.yaml).

Each rule maps one input variable to an effect in [0, 1] with a piecewise
linear curve (or a table for categorical variables). The effect is scaled by
the rule's strength into log-odds of violence. The generator sums the
contributions of the rules that apply and draws whether violence happens.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "configs" / "rules.yaml"
LEVELS = {"patient", "escort", "staff", "department", "calendar", "external"}
ACTORS = {"patient", "escort", "either"}
SHAPES = {"linear", "U", "inverse_U", "categorical", "binary"}


class RuleError(ValueError):
    """Raised when configs/rules.yaml is malformed."""


def load_rules(path=None) -> dict:
    with open(path or DEFAULT_PATH, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    validate(data)
    return data


def weight(rule: dict, data: dict) -> float:
    s = rule["strength"]
    return float(data["strength_weights"][s]) if isinstance(s, str) else float(s)


def validate(data: dict) -> None:
    ids = [r["id"] for r in data["rules"]]
    if len(ids) != len(set(ids)):
        raise RuleError("duplicate rule ids")
    for r in data["rules"]:
        rid = r["id"]
        for key in ("variable", "level", "actor", "shape", "strength", "note"):
            if key not in r:
                raise RuleError(f"{rid}: missing {key}")
        if r["level"] not in LEVELS:
            raise RuleError(f"{rid}: unknown level {r['level']!r}")
        if r["actor"] not in ACTORS:
            raise RuleError(f"{rid}: unknown actor {r['actor']!r}")
        if r["shape"] not in SHAPES:
            raise RuleError(f"{rid}: unknown shape {r['shape']!r}")
        s = r["strength"]
        if isinstance(s, str) and s not in data["strength_weights"]:
            raise RuleError(f"{rid}: unknown strength {s!r}")
        if r["shape"] == "categorical":
            vals = list(r.get("levels", {}).values())
            if not vals:
                raise RuleError(f"{rid}: categorical rule needs levels")
        else:
            pts = r.get("points")
            if not pts or len(pts) < 2:
                raise RuleError(f"{rid}: needs at least two points")
            xs = [p[0] for p in pts]
            if xs != sorted(xs):
                raise RuleError(f"{rid}: points must be sorted by x")
            vals = [p[1] for p in pts]
        if any(not 0.0 <= v <= 1.0 for v in vals):
            raise RuleError(f"{rid}: effects must be in [0, 1]")


def effect(rule: dict, x) -> np.ndarray:
    """Effect in [0, 1] of the rule at x (array-like). 0 below applies_from."""
    if rule["shape"] == "categorical":
        lv = rule["levels"]
        return np.array([lv[v] for v in np.atleast_1d(x)], dtype=float)
    x = np.asarray(x, dtype=float)
    xs, ys = zip(*rule["points"])
    out = np.interp(x, xs, ys)
    lo = rule.get("applies_from")
    if lo is not None:
        out = np.where(x < lo, 0.0, out)
    return np.atleast_1d(out)


def contribution(rule: dict, x, data: dict) -> np.ndarray:
    """Log-odds that this rule adds at x."""
    return weight(rule, data) * effect(rule, x)


def rules_table(path=None) -> pd.DataFrame:
    data = load_rules(path)
    rows = [{
        "id": r["id"], "variable": r["variable"], "level": r["level"], "actor": r["actor"],
        "shape": r["shape"], "strength": r["strength"],
        "curve": r.get("levels") or r.get("points"), "note": r["note"],
    } for r in data["rules"]]
    return pd.DataFrame(rows)


def rules_markdown(path=None) -> str:
    data = load_rules(path)
    df = rules_table(path).astype(str)
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    body = "".join("| " + " | ".join(r) + " |\n" for r in df.itertuples(index=False))
    qs = "".join(f"- **{q['id']}** ({q['rule']}): {q['question']}\n" for q in data["open_questions"])
    return head + body + "\n## Open questions\n\n" + qs
