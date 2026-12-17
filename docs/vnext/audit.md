# Research branch audit and implementation plan

Base v1.6-prereg-freeze at 31a5dca. Pre-implementation static inventory used all 34 tracked files, including AST traversal of every Python module and test, with focused manual review of the protocol, network, proof obligations and evaluation paths. This is not a line-by-line certification. Local untracked smoke README is historical. No private results, data, credentials or live holdout logs enter this branch.

| Area | Gap in base | Planned acceptance evidence, in order |
|---|---|---|
| Integrity | Windows checkout can change all 18 byte digests. Old README is untracked. | Separate worktree, LF, verify both blob and disk against unchanged manifest, run frozen tests |
| Geometry | docs/threat_model.md §4 contains placeholders. Slack concerns S only. Self may be absent from first quorum. | Prove local information theorem for both views, exhaustive deletion oracle, rounding argument and counterexamples |
| Runtime | src/atsa.py raises on invalid refiner, trusts Python membership and witness types. src/bracha_rb.py assumes validated callers. HTTP retries are not a total deadline. | Opt-in strict receiver, bounded frames, deterministic fallback, hard wall on live call, malformed/late tests |
| Liveness and accounting | src/atsa.py:741 stops at decision. prototype/tcp_atsa.py reads unbounded declared length, signs body without fresh run/receiver context and has a task per send. | Retain RB service, measure two cuts, authenticated bounded multiprocessing, replay and byte checks |
| Comparisons | Full runner already includes MAD, BLA, Krum/TM and NR. Capped BLA can decide after NACK. Embedding and claim tasks differ. SAC missing. | Matched first slices, shared initialization, named adaptations, cost tiers, unsafe controls, separate semantic smoke |
| Evidence | No general proof follows from invariant tests. Synthetic prefilled labels cannot establish semantic improvement. | TLC finite abstraction, Hypothesis, repeatable synthetic scaling, local model, report failures and reviewer risks |

## Analysis boundaries fixed before vNext runs

All new runs exploratory, including unsuccessful runs. No confirmatory labels, thresholds, exclusions, prompts, sample selection, model or hypothesis edits. Use only generated cases and a separate hand-written taxonomy fixture. No tuning using holdout metrics. Keep results outside legacy readers, never write full_summary.jsonl. Primary engineering checks are validity against original honest inputs, pairwise distance at most one, completion and message bounds. Report descriptive CPD only. For repeated matched cases average within case first, percentile paired cluster bootstrap for descriptive 95% intervals, no new p-values. Skip interval with fewer than five independent cases. No selecting best attacks/seeds. Latency percentiles are empirical distributions, not CIs. Report limits of small samples.

Preserve existing v1.6 comparison, two dataset gates, nine fixed secondary contrasts per dataset, multiplicity and missingness rules verbatim. Rejection control depends on valid component tests. A bootstrap approximation and signed-rank assumptions do not justify unconditional exact finite-sample calibration of a mean-null test. Any future confirmatory ASR comparison requires new independent data, power analysis, frozen decision rules and family before observation.

## Related work checked

* [Nowak and Rybicki, DISC 2019](https://arxiv.org/pdf/1908.02743), §§3–4. Safe intersections and tree centers are prior work. Prove the specific rounding bound separately. NR here denotes the shared Phase 2 implementation.
* [Bracha RB thresholds and communication](https://iris.uniroma1.it/retrieve/e4936bd7-3c2e-4c92-bf78-d876f0cfc9f7/Bonomi_preprint_Practical-Byzantine_2021.pdf), algorithm 1. Distinguish RB from a plain signed send.
* [Self-Anchored Consensus](https://arxiv.org/pdf/2605.09076), §4.1. Receiver scores each response and drops up to F strictly below self. State round budget and scoring substitutions.
* [Krum](https://proceedings.neurips.cc/paper/2017/file/f4b9ec30ad9f68f89b29639786cb62ef-Paper.pdf) assumes more than 2f+2 vectors for its resilience argument. No transfer of SGD guarantees to a taxonomy.
* [Asynchronous BLA](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.OPODIS.2020.4) has lattice validity and comparability objectives. A mapped label is a downstream diagnostic.

No priority or novelty claim. Existing adaptive adversary and content-aware scheduler limitations in frozen docs remain.
