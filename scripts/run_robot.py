"""Run the real-time robot process against a policy server; appends one health record per episode.

usage: python scripts/run_robot.py --addr 127.0.0.1:50051 --mode async --episodes 20 --health runs/health.jsonl
"""
import argparse
import json

from rtserve.robot import Robot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--addr", default="127.0.0.1:50051")
    ap.add_argument("--mode", choices=["async", "sync"], default="async")
    ap.add_argument("--hz", type=float, default=30.0)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=50_000)
    ap.add_argument("--ring", default="rtserve_frames")
    ap.add_argument("--health", default="runs/health.jsonl")
    a = ap.parse_args()
    r = Robot(a.addr, hz=a.hz, mode=a.mode, ring=a.ring, health_path=a.health)
    try:
        for s in range(a.seed0, a.seed0 + a.episodes):
            info, log = r.run_episode(seed=s)
            h = r.health(log)
            print(json.dumps({"seed": s, "outcome": info["outcome"], **{k: round(v, 1) for k, v in h.items()
                              if k in ("late_p99_ms", "action_age_p50_ms", "rtt_p99_ms", "held_frac")}}), flush=True)
    finally:
        r.close()


if __name__ == "__main__":
    main()
