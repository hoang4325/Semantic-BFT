# Semantic-BFT • ATSA vNext

This research branch adds strict anchored refinement, executable finite specifications and exploratory measurement tools alongside the frozen v1.6 implementation. The branch starts at `31a5dca`. The preregistered hypotheses, manifest and all frozen files remain unchanged. No live data or API credentials are needed to verify the exploratory evidence.

* [Audit and implementation sequence](docs/vnext/audit.md)
* [Definitions, proofs, counterexamples and bounds](docs/vnext/proofs.md)
* [TLA+ and PlusCal models](formal/README.md)
* [Measurements, interpretation and reviewer checklist](docs/vnext/results.md)
* [Machine-readable evidence](evidence/) and [configurations](experiments/)

## Reproduce

Run in a fresh checkout with full Git history for manifest verification. Commands below use PowerShell and Python 3.14. Activate the environment or substitute its Python executable in every command. The lean dependencies cover vNext. The legacy data and embedding workflows have separate requirements in requirements.txt.

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -r requirements-vnext.txt
python scripts/verify_manifest.py
python -m pytest -q -rs
python -m vnext.report --replay
python -m vnext.integrity
```

The report checks expected cells, replays the DES, re-executes each signed run's application delivery order offline and checks semantic request keys against recorded responses. It never opens a live model connection. Integrity checks the separate research digest list. See formal/README.md for TLC.

To produce independent files, choose a **new** output path for each invocation. TCP also writes gzip delivery traces by row index. Run from the repository root.

```powershell
python -m vnext.run experiments/paired.json results/dev/paired.jsonl
python -m vnext.run experiments/scale.json results/dev/scale.jsonl
python -m vnext.run experiments/tcp.json results/dev/tcp.jsonl --timeout 300
python -m vnext.run experiments/tcp_large.json results/dev/large.jsonl --timeout 420
python -m vnext.run experiments/semantic.json results/dev/replay.jsonl --cache evidence/local.json
python -m vnext.run experiments/force.json results/dev/force.jsonl --cache evidence/force.json
```

Every config requires `suite=vnext-exploratory`. Cartesian factors are [n,f] pairs, exact diameters, seeds, faults and variants. Each directed link has base delay plus uniform jitter in ms. The DES uses per-link seeded streams. The TCP relay uses seeded jitter and real process scheduling. Timing is never replayed. Faulty IDs are the last f members. Silent sends nothing, split equivocates between endpoints, lure pushes the final vertex with untrusted text and spam adds malformed messages. The target can coincide with the truth. These are finite scripts. Frozen attack suites remain available separately.

## Live local semantic experiment

No external API is used. For the recorded CPU-only run the model file was DeepSeek-R1-0528-Qwen3-8B-UD-Q4_K_XL.gguf from unsloth, revision eb48357c179d34dbf515983f798dfb8752a0f261, SHA-256 d52981546abfe5777437f9cd6e5562c850bc0b288e651297f711cec442737f5c. The llama-server binary reported build 13335 c873d177e. Start the local server in a separate terminal using your GGUF path.

```powershell
llama-server -m $model --alias atsa-local --host 127.0.0.1 --port 18439 -ngl 0 -t 4 -c 2048 -np 1 --reasoning off
python -m vnext.run experiments/semantic.json results/dev/live.jsonl --cache results/dev/new.json --port 18439 --timeout 90
```

Only loopback is supported. The endpoint must implement chat completions, grammar constraints, the stated model alias and usage reporting. An alias is not an attestation of weights. Check the file hash yourself when substituting deployments. No port means replay only. The payload digest includes the full prompt and decoding parameters. The cache is scoped to one live run, including its shared initial labels. Each cache miss has a separate process deadline and no retries. Model mismatch aborts the measurement, ordinary parse/transport failures fall back and remain counted. Use a fresh path for a different model. The bundled fixture is hand-written, never drawn from the protected split.

## Architecture and expansion

vnext/core.py validates strict int or string vertices, integer identities, witness shape and RB tag before dispatch to the existing protocol engine. vnext/bench.py drives DES. vnext/tcp.py runs real participant processes on persistent loopback sockets to a trusted relay, with a separate trusted control pipe per worker. Each envelope binds fresh run nonce, sender, destination, sequence and JSON payload to an Ed25519 signature verified by its recipient. The relay controls the schedule and cannot serve as a decentralized performance claim. Limits are 64 KiB per signed envelope, 1 KiB evidence, 128 deliveries per worker per batch, 1.2 million packets per TCP run, at most 100 participants and a 4 GiB preflight floor. The watchdog and these limits are harness constraints. An exceeded limit is an incomplete trial. No control-plane process is a Byzantine principal.

For physical hosts keep the signed envelope and state machine and move the worker launch and key distribution behind authenticated orchestration with a pinned membership/configuration digest. Replace the loopback relay with bounded per-peer queues and fair independent readers. Keep separate ingress budgets per authenticated peer, explicit delivery acknowledgments, retransmission and duplicate suppression. Record local monotonic durations and use a drain protocol or coordinator barrier before teardown. Run host/network isolation and fault tests before making multi-host claims. Exposing the current trusted control path on a public interface is unsupported.
