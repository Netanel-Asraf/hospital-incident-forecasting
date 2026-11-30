"""Load SimConfigs from the assumptions register (configs/assumptions.yaml)."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pandas as pd
import yaml

from hif.sim.hospital import SimConfig

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "configs" / "assumptions.yaml"
NOT_ASSUMPTIONS = {"n_days", "start", "ward_overrides"}   # run settings, not beliefs


def _load(path=None) -> dict:
    with open(path or DEFAULT_PATH) as f:
        return yaml.safe_load(f)


def register_values(path=None) -> dict:
    """{param: value} from the register (multi-param rows are unpacked)."""
    out = {}
    for row in _load(path)["register"]:
        params, values = row["param"], row["value"]
        if isinstance(params, list):
            if not isinstance(values, list) or len(values) != len(params):
                raise ValueError(f"{row['id']}: param/value length mismatch")
            out.update(zip(params, values))
        else:
            out[params] = values
    return out


def world_names(path=None) -> list[str]:
    return list(_load(path)["worlds"])


def world_config(name: str = "base", path=None, **run) -> SimConfig:
    """SimConfig = register values + world overrides + run settings (n_days, start)."""
    data = _load(path)
    if name not in data["worlds"]:
        raise KeyError(f"unknown world {name!r}; have {list(data['worlds'])}")
    params = register_values(path) | (data["worlds"][name] or {}) | run
    known = {f.name for f in dataclasses.fields(SimConfig)}
    unknown = set(params) - known
    if unknown:
        raise ValueError(f"not SimConfig parameters: {sorted(unknown)}")
    return SimConfig(**params)


def register_table(path=None) -> pd.DataFrame:
    rows = _load(path)["register"]
    df = pd.DataFrame(rows)[["id", "param", "value", "range", "assumption", "source", "check"]]
    return df


def register_markdown(path=None) -> str:
    df = register_table(path).astype(str)
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    body = "".join("| " + " | ".join(r) + " |\n" for r in df.itertuples(index=False))
    return head + body
