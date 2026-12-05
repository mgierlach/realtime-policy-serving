"""Kill the policy server (SIGKILL) mid-carry and show what the robot does.

Arms: no fault | kill + failsafe "hold" (hold joints and grip) | kill + failsafe "release" (naive: open the hand).
The server runs under the Supervisor, which restarts it; the robot reconnects on its own.
usage: python scripts/crash_demo.py --seeds 0 1 2 3 4 --out results/crash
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

from rtserve.backends import ReplayBackend
from rtserve.robot import Robot
from rtserve.supervisor import Supervisor


def run_arm(arm: str, seeds, port: int, kill_after_s: float, restart_delay: float):
    # fixed restart delay: every kill produces the same outage, independent of backoff state and machine load
    sup = Supervisor(["--backend", "replay", "--port", str(port), "--ring", f"rt_crash_{port}"],
                     restart_delay=restart_delay).start()
    time.sleep(1.5)
    robot = Robot(f"127.0.0.1:{port}", mode="async", ring=f"rt_crash_{port}",
                  failsafe="release" if arm.endswith("release") else "hold")
    rows, traces = [], {}
    for s in seeds:
        # kill tick: a few ticks into the expert's carry phase (with the warm-up handshake, robot tick == trajectory
        # step in async mode), so the object is in the air and moving when the server dies
        oracle = ReplayBackend(); oracle.reset(seed=s)
        carry = oracle.phases.index("carry") if "carry" in oracle.phases else len(oracle.phases) // 2
        state = {"killed": None, "kill_at": carry + int(kill_after_s * 30)}

        def hook(k, info, state=state):
            if arm == "no_fault" or state["killed"] is not None:
                return
            if k >= state["kill_at"]:
                state["killed"] = k
                sup.kill()

        robot.on_tick = hook
        n_events = len(sup.events)
        info, log = robot.run_episode(seed=s, max_ticks=500)
        tr = pd.DataFrame(log.trace, columns=["t", "connected", "held", "watchdog", "grip_force", "obj_z"])
        held_run = tr.held.astype(int).groupby((tr.held != tr.held.shift()).cumsum()).transform("size") * tr.held
        ev = sup.events[n_events:]
        t_kill = next((e["t"] for e in ev if e["event"] == "inject_kill"), None)
        t_spawn = next((e["t"] for e in ev if e["event"] == "spawn" and t_kill and e["t"] > t_kill), None)
        t_ready = next((e["t"] for e in ev if e["event"] == "ready" and t_kill and e["t"] > t_kill), None)
        rows.append(dict(arm=arm, seed=s, outcome=info["outcome"], kill_tick=state["killed"],
                         server_restart_s=(t_ready - t_kill) if t_ready and t_kill else np.nan,
                         spawn_to_ready_s=(t_ready - t_spawn) if t_ready and t_spawn else np.nan,
                         obj_z_at_end=float(info["object_pos"][2]),
                         longest_hold_s=float(held_run.max()) / 30.0, watchdog_ticks=log.watchdog,
                         overruns=log.overruns))
        traces[s] = tr
        print(json.dumps(rows[-1]), flush=True)
        time.sleep(1.0)
    robot.close(); sup.stop()
    return rows, traces


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(50_000, 50_010)))
    ap.add_argument("--kill_after_s", type=float, default=0.2, help="seconds into the carry phase")
    ap.add_argument("--out", default="results/crash")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    all_rows, all_traces = [], {}
    # short outage (0.1 s delay): the 1 s chunk buffer should ride through it; long outage (1.5 s): the buffer runs
    # out and the failsafe decides
    arms = [("no_fault", 0.1), ("kill_short", 0.1), ("kill_hold", 1.5), ("kill_release", 1.5)]
    for i, (arm, delay) in enumerate(arms):
        rows, traces = run_arm(arm, a.seeds, 50070 + i, a.kill_after_s, delay)
        all_rows += rows; all_traces[arm] = traces
    df = pd.DataFrame(all_rows); df.to_csv(out / "crash_demo.csv", index=False)
    print(df.groupby("arm").outcome.value_counts().unstack(fill_value=0).to_string())
    print(df.groupby("arm")[["server_restart_s", "spawn_to_ready_s", "longest_hold_s", "watchdog_ticks", "overruns"]]
          .mean().round(2)
          .to_string())

    s = a.seeds[0]
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.6), dpi=150, sharex=True)
    style = {"no_fault": ("#191919", "no fault (dashed; identical to 'hold' until the kill)"), "kill_hold": ("#257de0", "server killed 1.5 s, failsafe: hold grip"),
             "kill_release": ("#e5484d", "server killed 1.5 s, failsafe: open hand"),
             "kill_short": ("#9c9c9c", "server killed, short outage (chunk buffer rides through)")}
    for arm, tr_by_seed in all_traces.items():
        tr = tr_by_seed[s]; c, lab = style[arm]
        ls, z = ("--", 3) if arm == "no_fault" else ("-", 2)
        axes[0].plot(tr.t, 100 * tr.obj_z, color=c, lw=1.5 if ls == "--" else 2, ls=ls, zorder=z, label=lab)
        axes[1].plot(tr.t, tr.grip_force, color=c, lw=1.5 if ls == "--" else 2, ls=ls, zorder=z)
        if arm != "no_fault":
            wd = tr.t[tr.watchdog.astype(bool)]
            if len(wd):
                axes[0].axvspan(wd.min(), wd.max(), color=c, alpha=0.10, lw=0)
    axes[0].set_ylabel("object height (cm)", fontsize=8, color="#666666")
    axes[1].set_ylabel("grip force (N)", fontsize=8, color="#666666")
    axes[1].set_xlabel("time (s), 30 Hz control loop", fontsize=8, color="#666666")
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    for ax in axes:
        ax.tick_params(labelsize=7, length=0)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        for sp in ["left", "bottom"]:
            ax.spines[sp].set_color("#9c9c9c")
    fig.suptitle(f"Policy server SIGKILLed mid-carry (seed {s}); shaded: watchdog active until the restarted server "
                 "answers", x=0.01, ha="left", fontsize=9, color="#191919")
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(out / "crash_trace.png")


if __name__ == "__main__":
    main()
