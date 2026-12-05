# realtime-policy-serving (`rtserve`)

A latency budget, measured: a simulated tactile robot (tacsim, MuJoCo) runs as a wall-clock real-time process. It
talks to a separate policy-server process over gRPC, and camera frames travel through shared memory. The repo
measures what latency does to a manipulation policy and engineers the loop so latency costs as little as possible.

```
 robot process (30 Hz, wall clock)                         policy server process (supervised)
 ┌────────────────────────────────────┐   gRPC stream    ┌──────────────────────────────────┐
 │ control loop: physics step 3-5 ms  │ ── Observation ─▶│ reader thread → latest-wins box  │
 │ camera thread: renders at 60 fps   │   (state, touch, │ inference on newest obs only     │
 │ shm frame ring (seqlock) ──────────┼── slot, t_capt) │ ACT / replay oracle / hold       │
 │ chunk scheduler: sync | async      │◀─ ActionChunk ── │ (+ injected latency for studies) │
 │ watchdog: hold joints+grip         │   (obs_seq, n×7) └──────────────────────────────────┘
 │ health → JSONL → dashboard         │                     ▲ Supervisor restarts on crash
 └────────────────────────────────────┘
```

## Design choices (details and numbers in [DECISIONS.md](DECISIONS.md))
- **Latest-wins in both directions.** Neither side ever works through a backlog of stale messages.
- **Time-aligned chunks.** Every chunk carries the sequence number of the observation it answers. The robot executes
  action `k − obs_seq`, so a late chunk is joined in the middle rather than replayed from its first action. In async
  mode a newer chunk takes over with a 4-tick crossfade, written so it is bit-exact when the chunks agree.
- **Warm-up handshake** before each episode. Model loading and first-call compilation stay out of the real-time loop.
- **Safety:** the watchdog holds the joints *and the grip* while the policy is silent. A naive "open the hand"
  failsafe is kept as the contrast arm.
- **Camera as a device:** a render thread runs at its own rate, and frame age is measured and shown, not hidden in the tick.

## Engineering log (before → after)
| problem | fix | result |
|---|---|---|
| fixed-schedule catch-up after overruns | drop, don't queue (re-anchor the schedule) | p99 tick lateness 2.4 s → 31 ms |
| rendering inside the tick (61 ms of a 33 ms budget) | camera thread | 0 overruns, p99 lateness 4 ms, physics 3–5 ms |
| a crashed server deleted the robot's shared memory | reader unregisters from Python's resource tracker | recovery works; regression test fails without the fix |
| chunk blend not bit-exact; 1-ulp action differences flipped outcomes | `a + (1−w)(prev−a)` | async replay reproduces the expert tick for tick |

## Results
RESULTS_PLACEHOLDER

## Run it
```bash
uv run python -m rtserve.server --backend replay --port 50051           # or: --backend act --ckpt <touchpolicy run>
uv run python scripts/run_robot.py --addr 127.0.0.1:50051 --mode async --episodes 20 --health runs/health.jsonl
uv run python scripts/dashboard.py --health runs/health.jsonl           # http://127.0.0.1:8765
uv run python scripts/latency_sweep.py --backend replay --seeds 20 --out results/latency_replay
uv run python scripts/crash_demo.py --out results/crash
uv run pytest -q
```
The replay oracle serves the privileged scripted expert's trajectory and is for validating the plumbing and timing
only. It is open-loop in force, so success-vs-latency claims about *policies* come from the ACT backend.
