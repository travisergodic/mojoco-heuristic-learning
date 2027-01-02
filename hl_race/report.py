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
    hold = [r for r in rows if r["split"] in ("holdout", "audit")]
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=160)
    for group, color, label, side in ((dev, BLUE, "on the seeds it was tuned on (256 or 512 runs)", 6),
                                      (hold, ORANGE, "on unseen seeds (200 runs)", -14)):
        ax.scatter([r["time_mean"] for r in group], [100 * r["success"] for r in group], s=70, color=color,
                   edgecolor="white", linewidth=1.5, zorder=3, label=label)
        for r in group:
            ax.annotate(r["policy"], (r["time_mean"], 100 * r["success"]), xytext=(7 if side < 0 or r["policy"] != "race2" else -28, side),
                        textcoords="offset points", fontsize=9, color=INK)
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
