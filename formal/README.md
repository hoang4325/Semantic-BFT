# Finite checks

Use Java 21 and the [TLA+ release v1.7.4](https://github.com/tlaplus/tlaplus/releases/tag/v1.7.4) jar. From the checkout root run `python formal/check.py .venv/tla2tools.jar`. The driver checks the digest, regenerates the PlusCal translation in temporary storage and invokes TLC with a 1 GiB heap limit. See [the checked log](../evidence/tlc.txt).

All configurations have n=4 and f=1. Each is a separate abstraction.

* Broadcast models one authenticated instance with two values. Count all eligible honest sends, allow an extra adversarial contribution at every guard, and schedule enabled deliveries nondeterministically. Fairness applies only to guards satisfied without faulty help and honest-source VAL reception. Check consistency, integrity, validity and conditional totality, including a silent faulty broadcaster. Time, invalid bytes, signatures and message queues are abstract.
* Witness uses PlusCal to enumerate two accepted sender quorums, three honest broadcast sets and two independently chosen faulty sets. RB consistency is assumed. The assertion checks overlap in IDs. Extra entries or acceptances can only enlarge that overlap.
* Anchored uses the five-vertex path rooted at endpoint 0, sorted initial triples up to permutation, all anchored choices on all quorums and independent faulty INIT values. Later rounds use one globally consistent faulty value per round. With four broadcasters any two distinct three-subsets share only two IDs, so pairwise intersections of size at least three imply all the sets contain one common quorum. The model permits every combination of that quorum and its four-ID superset. It checks validity, the 2 then 1 diameter bounds, and progress under weak fairness of the abstract steps. This is not asynchronous implementation liveness verification.

The checks do not cover arbitrary trees or membership sizes, cryptographic implementations, or a refinement mapping to Python. General arguments and assumptions are in [the proofs](../docs/vnext/proofs.md).
