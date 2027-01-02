"""Check a plan with the unmodified upstream scripts/sim.py: single env, upstream timing.

python -m hl_race.official PLAN --repo PATH_TO_lsy_drone_racing [--runs 20] [--seed 5000]

The upstream evaluation is the same loop with 20 runs and a random seed; its score is the mean time
of the successful runs, and at least half must succeed.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("plan")
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--level", type=int, default=2)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=5000)
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args()
    os.environ["HL_RACE_PLAN"] = a.plan
    sys.path.insert(0, str(a.repo / "scripts"))
    import sim

    from . import ledger

    text = (a.repo / "config" / f"level{a.level}.toml").read_text()
    text = text.replace('control_mode = "state"', 'control_mode = "state"  # the one setting we rely on')
    assert "seed = -1" in text and 'control_mode = "state"' in text
    slow = []
    handler = logging.Handler()
    handler.emit = lambda r: slow.append(r.getMessage()) if "exceeded" in r.getMessage() else None
    logging.getLogger().addHandler(handler)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "level.toml"
        path.write_text(text.replace("seed = -1", f"seed = {a.seed}"))
        # absolute paths win over the script's own directories
        times = sim.simulate(str(path), str(Path(__file__).with_name("controller.py")), a.runs, False)
    ok = np.array([t for t in times if t is not None])
    s = {"episodes": len(times), "success": round(len(ok) / len(times), 4),
         "time_mean": round(float(ok.mean()), 4) if len(ok) else None,
         "time_std": round(float(ok.std()), 4) if len(ok) else None,
         "time_min": float(ok.min()) if len(ok) else None, "time_max": float(ok.max()) if len(ok) else None}
    print(a.plan, f"level{a.level}", "official sim.py", s, "late control steps:", len(slow))
    if not a.no_log:
        ledger.append({"kind": "eval", "change": "recheck", "policy": a.plan, "level": a.level,
                       "split": f"official-{a.seed}", **s, "env_steps": 0, "late_steps": len(slow),
                       "verdict": "", "note": "upstream scripts/sim.py; env steps not counted"})


if __name__ == "__main__":
    main()
