# Research progress

Append dated evidence after each gate. Work only in the research worktree. Preserve 31a5dca, its original manifest, private data, endpoints and logs. Never run freeze, resume or artifact generation on the protected cohort from this worktree.

## 2026-12-17 • intake

Resumed the existing branch at 03b837c. Original checkout remains detached at the tag. Both report inputs located in the original docs folder. Parsed all 27 PDF pages, inspected a rendered formula page and cross-checked Markdown. Traversed all 86 tracked files, parsing Python AST and structured evidence including compressed traces. Manual review concentrated on protocol, proof, accounting and inference paths. Existing research integrity 85/85 and preregistration 18/18 passed before changes. Scope and planned screening recorded in IMPLEMENTATION_PLAN.md. A preliminary ID-only comparison flagged historical exposure. No outcomes consulted. Next gates B/C/D.

## 2026-12-17 • P0 validation

- E1. [Geometry](../../evidence/research/geometry.json) reproduces 360 at t=5 and 390 at t=1002. 7,198 canonical views on 21 labelled trees and 3,000 independent seeded checks completed. [Drain TLC](../../evidence/research/drain.txt) passed 3,348 distinct states for one correct RB instance. A temporal arithmetic expression failed TLC evaluation initially. Progress now names the equivalent terminal state of both full send sets with the cut taken.
- E0 incomplete. [Metadata](../../evidence/research/provenance.json) includes 20/20 old T_B IDs in the registered 80, including all five earlier smoke IDs, none in the 21 excluded pilots. 793 distinct cells in the three local v1.6 files at snapshot, conditional on the default three protocol seeds. No scores exported. See [synthetic calibration](../../evidence/research/calibration.json).
- Deadline. First Windows spawn test timed out on all four calls due to eager statistics imports in its test module. Moved those imports inside the corresponding tests without changing the two-second limit. [P0 tests](../../evidence/research/p0.txt) now pass including one deliberate stall, exception, boolean rejection and successful return. Cold start counts toward the deadline. Remaining E0 issues require provenance records outside these files. Next E2/E3/E4.
