# Exploratory evidence after the ATSA report

Study scope was recorded at e8370d5. These synthetic trials are separated from the preregistered cohort. No provider calls, real tokens, holdout outcomes or unblinded selection were used here. See the [audit](AUDIT.md), [derivations](THEORY.md), [prior baseline and scale runs](../vnext/results.md), [machine-readable results](../../evidence/research/summary.json) and [open gates](IMPLEMENTATION_PLAN.md).

## E2 • Which effect is identifiable?

The [design](../../experiments/research/screen.json) crosses five shared seeds with sizes, shapes and attacks. Each correct initial vote is the synthetic true leaf with probability .55, and otherwise uniform on all vertices, including that leaf. Within a cell all arms use the same votes and tree. Delays are keyed by seed, sender, receiver, message class, round, origin as applicable and occurrence number. All non-NR arms saw matching INIT slices. Absolute send times still depend on computation and arrival order. The pass-through arm retains INIT but keeps self. It changed the decision vector relative to direct NR in **38 of 395** cells. Comparing to NR alone confounds scheduling with refinement.

All 4,345 simulated rows completed. The following averages weight cells equally, and correct nodes equally within a cell. Calls count mock operations beyond initialization summed over correct nodes per run. A violation means at least one final correct answer outside the initial correct hull or some two answers more than one edge apart, recorded separately. Primary row identifiers are attack and arm. The nested case uses shared implementation aliases, e.g. lure for targeted. Synthetic times cannot estimate inference latency.

| Arm | Mean CPD | Exact leaf | Extra calls | Hull failures /395 | Spread >1 /395 |
|---|---:|---:|---:|---:|---:|
| Anchored | .4929 | .4380 | 3.46 | 0 | 0 |
| Original S | .4572 | .3707 | 1.13 | 0 | 0 |
| INIT pass-through | .3650 | .2669 | 0.00 | 0 | 0 |
| Direct NR | .3570 | .2538 | 0.00 | 0 | 0 |
| Shallow center | .2639 | .1696 | 0.00 | 0 | 0 |
| Minimum sum distance | .3834 | .3266 | 0.00 | 0 | 0 |
| Exact support then depth | .5429 | .5089 | 0.00 | 0 | 0 |
| Self-only mock | .3650 | .2669 | 3.46 | 0 | 0 |
| SAC adapted, one update | .5655 | .5218 | 10.13 | 0 | 362 |
| SAC adapted, projected then NR | .3878 | .2992 | 10.13 | 0 | 0 |
| Projection removed, diagnostic | .5701 | .5190 | 3.46 | 0 | 0 |

CPD is the LCA depth divided by true depth, with zero for root truth. Hierarchical precision divides by output depth with zero for root prediction. Recall equals CPD. Per-node F1 is twice common depth divided by the sum of both depths, or zero when this sum vanishes. Deep wrong means a wrong maximum-depth prediction. Depth error is normalized by tree height. Phase 2 loss is signed pre-agreement CPD minus final CPD. For anchored it averaged .0964. Local regret compares the best score on A to the actual input to Phase 2. The mean was .1642. All these are observer-side measurements.

- In 2,000 anchored views S was a singleton 1,490 times. A expanded 1,145 times, increased the attainable CPD ceiling over S alone 521 times and triggered 1,366 times. In the 1,260 views at n=3f+1 every S was a singleton, A expanded 857 times and the ceiling improved 406 times. By [T3](THEORY.md) this entire ceiling gain is already available from the additional choice of self. Expansion does not imply a gain from intermediate points.
- The deterministic support control beat anchored mock CPD using raw INIT label counts within A. The mock refiner counts evidence retained by the S filter then projects. The two see different effective evidence. The raw-count choice is an important comparator for future studies. It cannot establish a preference for a real model. Center and median here also use A. On trigger the self-only mock counts one update and returns self. SAC uses one reciprocal-distance scoring batch and one weighted update per correct node. This is an adaptation with no native prompts. Earlier MAD, Majority, Krum/TM, BLA and RB→LLM→Phase2 controls used a different design. Do not pool them.
- 236 anchored proposals were outside A. Removing projection had zero observed final validity failures in this screen. The separate forced-proposal mutation test remains a counterexample. Absence of failures under plurality is insufficient to claim arbitrary-refiner validity. See [tests](../../tests) and the [proof](THEORY.md).

## E4 • Finite adversary screen

Split sends the first or last vertex based on recipient parity. In the targeted arm, b colluding faulty participants know the original correct votes **and truth**. They choose the lowest-CPD wrong point of the original correct hull, breaking ties by greater depth then smaller ID. They are silent if none exists. Otherwise each sends one INIT plus VAL, ECHO and READY for its own origin in each round to each correct receiver. The budget is b h (1+3R) logical frames. This script is chosen before execution. Correct processes do not receive truth or an explicit target field. The text is ignored by the mock.

Of 120 targeted cells, 118 had a target and at least one anchored gate. In 56/118 the final mean distance to target was smaller than matched NR. In 9/118 NR was already at zero distance. At least one anchored output reached the target in 48/118. Compared with the matched silent arm, mean CPD fell .472458 and mean extra mock calls increased .652542. Eligibility depends on the mechanism, so these conditional descriptive rates cannot estimate a population attack success probability. All five seed groups had some movement. The 118 cells are dependent. No confirmatory p-values, joint security interval, text-attack robustness or clinical reliability claim follows.

## E3 • Two separate loopback series

Windows 10 build 19045, 20 logical CPUs, 34,070,847,488 bytes reported RAM, Python 3.14.7. Each run uses one spawned participant per ID, an authenticated Ed25519 envelope and a trusted relay. D=4, split, seeded 2 + U[0,1] ms injected delay per message. The host was shared, with other work including test execution during part of the repeat. CPU affinity, socket buffers, background load and power state were uncontrolled. All 20 seeds per size completed in each series. Both recorded zero hull violations, agreement violations and rejected signature frames. No invalid signatures were deliberately injected into these runs.

The first series records last decision, end-of-batch cutoff and full drain. Times below are nearest-rank percentiles over runs from the relay start in milliseconds. With 20 trials the p99 is the maximum. Throughput averages h divided by last-decision seconds. It measures correct node decisions within one batch, with no inter-request steady state. CPU sums coordinator and worker process CPU intervals. Memory sums their high-water marks, which need not be concurrent.

| n,f | Last p50 / p95 / p99 | Drain p50 | Mean decisions/s | CPU s | Peak MiB | Mean wall s incl. launch |
|---|---|---:|---:|---:|---:|---:|
| 4,1 | 52.93 / 63.82 / 75.74 | 52.95 | 55.42 | .123 | 133 | .502 |
| 8,2 | 183.36 / 216.08 / 220.43 | 183.43 | 31.59 | .872 | 244 | .833 |
| 16,5 | 766.23 / 847.91 / 865.07 | 766.29 | 14.52 | 4.906 | 472 | 1.783 |

The [original records](../../evidence/research/loopback/tcp.jsonl) omit first decision. A [separate instrumentation repeat](../../evidence/research/timing/tcp.jsonl) keeps all relay observation times in order. The coordinator observes a decision after a participant processes a batch. It does not measure the participant's internal instant of decision. No values were imputed into the first series.

| n | First p50 / p95 / p99 | Last p50 / p95 / p99 | Drain p50 |
|---|---|---|---:|
| 4 | 54.15 / 69.74 / 74.45 | 55.03 / 69.86 / 75.46 | 55.07 |
| 8 | 179.30 / 215.64 / 224.15 | 180.05 / 217.36 / 225.14 | 180.09 |
| 16 | 743.47 / 877.83 / 928.12 | 744.49 / 879.52 / 928.65 | 744.56 |

Mean first-series full-drain sends including self and faulty traffic were 273, 1,668 and 10,769. Compact payload bytes averaged 5,157, 32,916 and 220,131 respectively. Signed logical framing raises these to 29,727, 183,036 and 1,189,341. Each frame counts the 4-byte length, 22-byte header and 64-byte signature once. Physical TCP traffic also includes both relay legs, batch controls, handshakes and network overhead. The traces preserve delivery order and payload for replay. Live workers verify signatures. Replaying the traces checks logical sends, node states and framing counts without re-verifying cryptographic signatures or reproducing wall times.

[Admission replay](../../evidence/research/admission.json) uses the original series only. After authentication and syntax checks a sender gets one slot per action, at most 1+R(2+2n), for INIT, own VAL, WITNESS and each origin's ECHO and READY. Slots persist for the session. Active peers are serviced round-robin. Of 180,120 total deliveries to correct receivers, no valid correct send was dropped. Enqueuing each trace before servicing gave at most 684 pending actions per receiver. A unit test sends 10,000 duplicate-or-first and 10,000 malformed attempts. This is an offline component test. Relay-level backpressure, pre-authentication CPU pressure and independent host failures remain open.

## Reproduction

Use a clean research checkout, Python 3.14.7, [dependencies](../../requirements-vnext.txt) and the [pinned TLC setup](../../formal/README.md). Commands assume an activated environment and repo root. Verify the archived evidence before generating new data. The final command block writes new paths only.

~~~powershell
python scripts/verify_manifest.py
python -m vnext.integrity
python -m research.verify
python -m pytest -q -rs
python formal/check.py .venv/tla2tools.jar
Push-Location research/formal
java -XX:+UseParallelGC -Xmx512m -cp ../../.venv/tla2tools.jar tlc2.TLC -workers 2 -metadir ../../.venv/states Drain.tla
Pop-Location
python -m research.geometry
python -m research.calibration
python -m research.evaluate --replay
python -m research.tables --check
python -m research.admission evidence/research/loopback
~~~

~~~powershell
New-Item -ItemType Directory results/fresh
python -m research.screen results/fresh/screen.jsonl.gz
python -m research.tcp results/fresh/timing
python -c "from pathlib import Path as P; from research.evaluate import screen,tcp; p=P('results/fresh'); print(screen(p/'screen.jsonl.gz',True),tcp(p/'timing',observations=True))"
~~~

The separate metadata command `python -m research.provenance <results_root>` requires an authorized, locked export with the expected filenames. Public synthetic replay does not require private files. Checksums detect changes relative to the checked-out manifest and are not signatures. A trace cannot establish population quality, and no finite state count proves unbounded correctness.
