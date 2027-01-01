"""Draw results/sample_efficiency.png from the ledger: every trial, and the running best."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import ledger


def main():
    rows = [r for r in ledger.read() if r["split"] == "dev" and r.get("goal", "return") == "return"
            and r["episodes"] == 20]
    x = [r["cumulative_env_steps"] / 1e6 for r in rows]
    y = [r["mean"] for r in rows]
    best, run = [], float("-inf")
    for v in y:
        run = max(run, v)
        best.append(run)
    fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
    ax.step(x, best, where="post", color="#1f5fa8", lw=2, label="best so far")
    for change, marker, color in (("structural", "o", "#d1495b"), ("scalar", ".", "#8a8f98"),
                                  ("baseline", "x", "#8a8f98"), ("simplify", "s", "#2e8b57")):
        pts = [(a, b) for a, b, r in zip(x, y, rows) if r["change"] == change]
        if pts:
            ax.scatter(*zip(*pts), marker=marker, color=color, s=45, zorder=3, label=change)
    seen = float("-inf")
    for a, b, r in zip(x, y, rows):
        if r["change"] == "structural" and b > seen:
            ax.annotate(f"{r['policy']} {b:.0f}", (a, b), xytext=(-6, 8), textcoords="offset points",
                        fontsize=8, ha="right")
        seen = max(seen, b)
    ax.set(xlabel="environment steps, all searches included (millions)",
           ylabel="mean return, 20 dev seeds", title="Walker2d-v5: gradient-free heuristic learning")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower center")
    fig.tight_layout()
    fig.savefig(ledger.RESULTS / "sample_efficiency.png")
    ledger.write_summary()


if __name__ == "__main__":
    main()
