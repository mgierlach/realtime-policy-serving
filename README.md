# realtime-policy-serving (`rtserve`)

> **In plain words.** A robot's AI model often runs on a separate computer, so its answers arrive late. This repo measures how much that delay hurts a robot picking things up, and builds the plumbing (and the safe behaviour when the model crashes) so the delay costs as little as possible. Every real deployment has this delay, and offline tests never show it.

A latency budget, measured: a simulated tactile robot (tacsim, MuJoCo) runs as a wall-clock real-time process. It
talks to a separate policy-server process over gRPC, and camera frames travel through shared memory. The repo
measures what latency does to a manipulation policy and engineers the loop so latency costs as little as possible.

Short version for reviewers: [ONE_PAGER.md](ONE_PAGER.md).

**At a glance**
- **Async serving with time-aligned chunks hides 300 ms of inference latency completely** (replay oracle: 85% success
  and 7.3 s episodes at every latency; sync falls to 75% and 12.5 s).
- **The failsafe matters more than the restart:** with a 1.5 s server outage mid-carry, holding the grip keeps 9/10
  episodes; the usual "open the hand" failsafe keeps 6/10.
- **The serving loop can break a policy that works offline:** replacing ACT's chunk on every tick made it fail to
  grasp in 24/30 episodes. Robot-side temporal ensembling brings that to 0/30 and makes motion 6× smoother.

![latency](results/latency_replay_quiet/latency_sweep.png)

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
Idle machine, 2026-12-06. Full tables: `results/*/summary.csv`, `results/crash/crash_demo.csv`.

| replay oracle, 20 seeds | 0 ms | 100 ms | 200 ms | 300 ms |
|---|---|---|---|---|
| async success / episode time | 85% / 7.3 s | 85% / 7.3 s | 85% / 7.3 s | 85% / 7.3 s |
| sync success / episode time | 85% / 7.9 s | 80% / 9.8 s | 80% / 11.4 s | 75% / 12.5 s |

- **Async with time-aligned chunks hides up to 300 ms of inference latency completely.** In sync mode the robot stands
  still for 54% of ticks at 300 ms.
- **Crash recovery (SIGKILL mid-carry, 10 seeds per arm):** no fault 9/10; 0.1 s outage 9/10 (the chunk buffer rides
  through it); 1.5 s outage with the hold failsafe 9/10; the same outage with an open-hand failsafe 6/10, with 4 drops.
  Server spawn-to-ready takes 0.09 s.
- **ACT vision+touch backend, 30 seeds:** success is at the policy's floor (0–13%) everywhere, so there is no
  latency slope to read. The finding is an interaction instead: async at 0 ms replaces the chunk on every tick, and
  ACT fails to grasp in 24/30 episodes. At 100 ms or more each chunk runs for a few ticks and grasping comes back.
  Newest-chunk-wins is wrong for chunked policies. **Fixed:** with robot-side temporal ensembling (`ensemble=0.01`),
  not-grasped at 0 ms drops from 24/30 to 0/30, jerk falls 6× and episodes take 5.0 s instead of 17.7 s; `min_exec=8`
  gets 5/30. Replay results are identical with either option. Details in DECISIONS.
- Known issue: the kill-to-ready time logged in the crash demo is wrong for 4/10 kill_short episodes (~63 s while the
  episode succeeded). It looks like event matching across restarts, so spawn-to-ready is reported instead.


## Deployment checklist (what this repo taught me)
1. Measure the latency budget end to end (capture → inference → actuation), not just model time; publish frame age.
2. Serve asynchronously and time-align chunks to the observation they answer; never replay a late chunk from its start.
3. For chunked policies, decide how chunks hand over: ensemble or hold each for a minimum number of ticks.
   "Newest wins" changes the policy's behaviour.
4. Pick the failsafe per task: for carried objects, hold position and grip; don't open the hand.
5. Supervise the server, keep warm-up out of the control loop, and test recovery with a real SIGKILL.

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

## License
MIT (see `LICENSE`).
