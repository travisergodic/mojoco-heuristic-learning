"""Draw results/race/progress.png from the ledger: success against race time, one dot per version."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import ledger

BLUE, ORANGE, INK, SOFT = "#257de0", "#f47230", "#191919", "#666666"


def main():
    rows = [r for r in ledger.read() if r["level"] == 2 and r["time_mean"] and r.get("verdict") != "start kept"]
    dev = [r for r in rows if r["kind"] == "search"]
    unseen = {r["policy"]: r for r in rows if r["split"] in ("holdout", "audit", "audit2")}  # latest check counts
    hold = list(unseen.values())
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=160)
    for group, color, label, size in ((dev, BLUE, "on the seeds it was tuned on (256 or 512 runs)", 35),
                                      (hold, ORANGE, "on seeds never tuned on (200 or 400 runs)", 90)):
        ax.scatter([r["time_mean"] for r in group], [100 * r["success"] for r in group], s=size, color=color,
                   edgecolor="white", linewidth=1.5, zorder=3, label=label)
    for r in hold:
        ax.annotate(r["policy"], (r["time_mean"], 100 * r["success"]), xytext=(7, 7),
                    textcoords="offset points", fontsize=10, color=INK)
    ax.set_xlabel("mean time of successful runs (s), faster to the left", color=SOFT)
    ax.set_ylabel("success rate (%)", color=SOFT)
    ax.set_title("lsy_drone_racing level 2: race time and success of each version", loc="left", color=INK, fontsize=12)
    ax.set_ylim(40, 100)
    ax.grid(color="#e6e6e6", lw=0.8)
    ax.tick_params(colors=SOFT, length=0)
    ax.spines[:].set_visible(False)
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(ledger.LEDGER.with_name("progress.png"))


if __name__ == "__main__":
    main()
