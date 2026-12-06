"""Success and timing vs injected policy latency, sync vs async chunk execution.

The policy server runs as a separate supervised process (as in deployment); latency is injected server-side.
usage: python scripts/latency_sweep.py --backend replay --seeds 20 --out results/latency_replay
       python scripts/latency_sweep.py --backend act --ckpt <touchpolicy run> --seeds 50 --out results/latency_act
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tacsim.evaluate import wilson

from rtserve.robot import Robot
from rtserve.supervisor import Supervisor


def jerk(actions):
    a = np.stack(actions)[:, :5]
    return float(np.abs(np.diff(a, n=2, axis=0)).mean()) if len(a) > 3 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["replay", "act"], default="replay")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--latencies", type=float, nargs="+", default=[0, 50, 100, 200, 300])
    ap.add_argument("--modes", nargs="+", default=["async", "sync"])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=50_000)
    ap.add_argument("--out", default="results/latency_replay")
    ap.add_argument("--min_exec", type=int, default=1, help="async: execute each chunk for at least N ticks")
    ap.add_argument("--ensemble", type=float, default=None, help="async: robot-side temporal ensembling coefficient")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "episodes.csv"
    done = pd.read_csv(rows_path) if rows_path.exists() else pd.DataFrame()
    port = 50200
    for mode in a.modes:
        for lat in a.latencies:
            if len(done) and ((done["mode"] == mode) & (done.latency_ms == lat)).sum() >= a.seeds:
                continue
            port += 1
            sargs = ["--backend", a.backend, "--port", str(port), "--ring", f"rt_sweep_{port}",
                     "--latency_ms", str(lat)]
            if a.backend == "act":
                sargs += ["--ckpt", a.ckpt]
            else:
                sargs += ["--progress", "time" if mode == "async" else "count"]
            sup = Supervisor(sargs).start()
            robot = Robot(f"127.0.0.1:{port}", mode=mode, ring=f"rt_sweep_{port}", min_exec=a.min_exec,
                          ensemble=a.ensemble)
            rows = []
            for s in range(a.seed0, a.seed0 + a.seeds):
                info, log = robot.run_episode(seed=s)
                h = robot.health(log)
                rows.append(dict(mode=mode, latency_ms=lat, seed=s, outcome=info["outcome"],
                                 success=info["outcome"] == "success", duration_s=log.ticks / 30.0,
                                 held_frac=h["held_frac"], action_age_p50_ms=h["action_age_p50_ms"],
                                 action_age_p99_ms=h["action_age_p99_ms"], late_p99_ms=h["late_p99_ms"],
                                 overruns=log.overruns, jerk=jerk(log.actions), restarts=sup.restarts))
            robot.close(); sup.stop(); time.sleep(0.5)
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.to_csv(rows_path, index=False)
            g = pd.DataFrame(rows)
            print(json.dumps(dict(mode=mode, latency_ms=lat, success=g.success.mean(),
                                  duration_s=round(g.duration_s.mean(), 2), held=round(g.held_frac.mean(), 2),
                                  age_p50=round(g.action_age_p50_ms.mean(), 1))), flush=True)

    D = done
    summ = []
    for (mode, lat), g in D.groupby(["mode", "latency_ms"]):
        k, n = int(g.success.sum()), len(g)
        lo, hi = wilson(k, n)
        summ.append(dict(mode=mode, latency_ms=lat, n=n, success=k / n, lo=lo, hi=hi,
                         duration_s=g.duration_s.mean(), held_frac=g.held_frac.mean(),
                         action_age_p50_ms=g.action_age_p50_ms.mean(), jerk=g.jerk.mean()))
    S = pd.DataFrame(summ); S.to_csv(out / "summary.csv", index=False)
    print(S.round(3).to_string(index=False))

    color = {"async": "#257de0", "sync": "#e5484d"}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), dpi=150)
    for mode, g in S.groupby("mode"):
        c = color.get(mode, "#666666")
        axes[0].fill_between(g.latency_ms, g.lo, g.hi, color=c, alpha=0.15, lw=0)
        axes[0].plot(g.latency_ms, g.success, "o-", color=c, lw=2, ms=5, label=mode)
        axes[1].plot(g.latency_ms, g.duration_s, "o-", color=c, lw=2, ms=5)
        axes[2].plot(g.latency_ms, g.action_age_p50_ms, "o-", color=c, lw=2, ms=5)
    titles = ["success (95% Wilson CI)", "episode duration (s)", "action age p50 (ms)"]
    for ax, t in zip(axes, titles, strict=True):
        ax.set_title(t, loc="left", fontsize=9, color="#191919")
        ax.set_xlabel("injected policy latency (ms)", fontsize=8, color="#666666")
        ax.tick_params(labelsize=7, length=0)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        for sp in ["left", "bottom"]:
            ax.spines[sp].set_color("#9c9c9c")
    axes[0].set_ylim(0, 1.02); axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Sync vs async chunk execution under latency ({a.backend} policy, 30 Hz, n={a.seeds} per point)",
                 x=0.01, ha="left", fontsize=10, color="#191919")
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(out / "latency_sweep.png")


if __name__ == "__main__":
    main()
