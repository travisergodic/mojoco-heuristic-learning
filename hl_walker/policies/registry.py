"""Name -> policy class, with the currently adopted parameters loaded from JSON."""

from __future__ import annotations

import json
from pathlib import Path

from .baselines import Random, Zero
from .cpg import CPG, CPGBalance, CPGLegFB, CPGReset, CPGSplit, CPGWarp, CPGWarpFB
from .fsm import FSM
from .mpc import MPC

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
POLICIES = {c.name: c for c in (Zero, Random, CPG, CPGBalance, CPGReset, CPGSplit, CPGWarp, CPGLegFB,
                                CPGWarpFB, FSM, MPC)}


def load_config(name: str) -> dict:
    """Params of an adopted config, e.g. "cpg" or the variant "cpg@walk"."""
    path = CONFIG_DIR / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def make_policy(name: str, params: dict | None = None):
    return POLICIES[name.split("@")[0]](load_config(name) if params is None else params)
