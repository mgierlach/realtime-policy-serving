# realtime-policy-serving in one page

**Problem.** A policy that works offline meets a 30 Hz control loop, a camera, a network hop and a server that can
crash. How much latency can a manipulation policy absorb, and what should the robot do when the policy goes silent?

**What I built.** A simulated tactile robot (MuJoCo) as a wall-clock real-time process, a supervised policy server
over gRPC, camera frames through shared memory, a watchdog, and a health dashboard. The policy is either a replay
oracle (to validate the plumbing) or a trained ACT model. Latency is injected on the server side.

**Results.**
| | |
|---|---|
| async, time-aligned chunks vs sync, at 300 ms latency | 85% vs 75% success, 7.3 s vs 12.5 s per episode |
| 1.5 s server outage mid-carry: hold grip vs open hand | 9/10 vs 6/10 |
| ACT with "newest chunk wins" at 0 ms | not grasped in 24/30 |
| same with robot-side temporal ensembling | not grasped in **0/30**, motion 6× smoother, episodes 5.0 s instead of 17.7 s |
| engineering fixes, before → after | p99 tick lateness 2.4 s → 31 ms; rendering moved off the control tick |

![latency](results/latency_replay_quiet/latency_sweep.png)

**What it means.** Latency itself is cheap to hide if chunks are time-aligned. What isn't cheap is the interaction
between the serving loop and the policy: a chunked policy needs a handover rule, and the failsafe is a task decision.
Serving can stop a policy from being broken by its loop, but it can't make it better than it is offline.

**Next.** Measure on a real GPU server and a quantised VLA; fix the crash demo's restart-time event matching.
