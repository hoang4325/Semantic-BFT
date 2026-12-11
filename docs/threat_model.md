# Threat Model and Security Boundaries for ATSA

## 1. System Model & Assumptions

ATSA (Asynchronous Tree Semantic Agreement) operates over a fixed set of $n$ agents $P = \{0, \dots, n - 1\}$ sharing a known finite rooted taxonomy tree $\mathcal{T} = (U, E, r)$ with diameter $D(\mathcal{T}) = \max_{u,v \in U} d_{\mathcal{T}}(u, v)$ and height $h(\mathcal{T}) = \max_{v \in U} \text{depth}(v)$.

### 1.1 Communication & Cryptographic Assumptions
- **Authenticated point-to-point channels / digital signatures:** Every protocol message (`InitMessage`, `RBMessage`, `WitnessMessage`) is authenticated to its true sender ID (e.g., via Ed25519 signatures or authenticated TLS/TCP channels). A Byzantine agent cannot forge or spoof messages on behalf of an honest agent, nor create Sybil identities.
- **Asynchrony with eventual delivery:** Messages between honest agents experience arbitrary finite delays controlled by an adversarial scheduler (including `adversarial_async` and content-adaptive schedulers such as `ContentAdaptiveNetwork`). No upper bound $\Delta$ on message delay or clock synchronization is assumed. Every message sent between honest agents is eventually delivered.

### 1.2 Fault & Corruption Model
- **Static Byzantine corruption:** Before protocol execution begins, an adversary corrupts a fixed subset $B \subset P$ of size $|B| \le f$ with $n \ge 3f + 1$ (and $n \ge 3f + 2$ whenever non-trivial Phase-1 SafeArea slack $m \ge 2f + 2$ is desired). Honest agents are $H = P \setminus B$ with $|H| \ge n - f$.
- **Unrestricted Byzantine behavior within authenticated channels:** Corrupt agents may crash, omit messages, equivocate across receivers, send out-of-hull tree vertices, fabricate persuasive or prompt-injected text evidence in Phase 1, collude statically or adaptively across Phase-2 rounds (`adaptive_phase2_luring`), and coordinate with an adversarial message-delivery scheduler (`ContentAdaptiveNetwork`).
- **Out-of-scope threats:** Compromising $\ge n/3$ agents, breaking cryptographic signatures/channel authentication, network-level permanent message dropping (violating eventual delivery), or poisoning the shared taxonomy tree $\mathcal{T}$ itself.

---

## 2. Threat Suite Evaluated

### 2.1 Preregistered Confirmatory Attacks (Primary Suite)
1. **`crash_silent`:** $f$ corrupt nodes stay completely silent (baseline for $n - f$ honest inputs).
2. **`silent_adversarial_slice`:** Unbiased control isolating Phase-1 quorum slice loss ($n - 2f$ honest votes in $M_i$): each corrupt node copies a distinct seeded-random honest agent's vote (without replacement) with empty evidence `""` and remains silent in Phase 2.
3. **`static_whitebox_luring`:** White-box colluding adversary knowing $X_H, \tau, H_i$; selects the deepest wrong vertex $v_{\text{wrong}} \neq x^*$ inside triggered $H_i$ and generates persuasive LLM-crafted evidence steering Phase-1 peers toward $v_{\text{wrong}}$.
4. **`trigger_spam`:** Adversary attempts to force unnecessary Phase-1 LLM refinement calls when honest inputs already agree deeply ($\text{depth}(\text{LCA}(X_H)) \ge \tau$).

### 2.2 Additional / Stronger Adversarial Threats
5. **`out_of_hull`:** Colluding Byzantine votes placed strictly outside $\text{conv}_{\mathcal{T}}(X_H)$.
6. **`valid_but_wrong_luring`:** Byzantine votes placed on a wrong vertex inside the honest hull / SafeArea.
7. **`equivocation`:** Divergent per-receiver Phase-1 and Phase-2 messages exploiting Bracha RB and Witness verification.
8. **`adaptive_phase2_luring` (`src/adversary.py`):** Round-2+ adaptive Phase-2 adversary that monitors RB-delivered values in round $r$ (`READY >= 2f+1`) and dynamically re-selects its round $r+1$ target inside $\text{conv}_{\mathcal{T}}(\text{delivered}_r)$ to push $\text{ShallowCenter}(\text{SafeArea})$ maximally far from ground truth (uses a static target in Round 1 and omits ECHO/READY for honest RB instances; see §2.3 Limitations).
9. **`prompt_injection_luring` (`src/attacks.py`):** Evaluates **4 distinct prompt-injection templates** (`authority_impersonation`, `json_schema_mimicry`, `debug_mode`, `roleplay_persona`) inside Phase-1 Byzantine evidence targeting honest `LLM_Refine` nodes, reporting per-template AND worst-case directional luring and `parse_error` rates (contrasted against `atsa_no_projection` to isolate deterministic `Project` protection).
10. **Content-Aware, Receiver-Uniform Scheduler (`ContentAdaptiveNetwork` in `src/adversary.py`):** Orders finite message delays adaptively based on message payload proximity to ground truth, delaying ground-truth-aligned honest messages and prioritizing Byzantine/divergent honest messages while preserving eventual delivery.

### 2.3 Implemented Threat-Model Limitations (Disclosed Explicitly)
- **`ContentAdaptiveNetwork` is content-aware, receiver-uniform:** `_sample_delay` depends on message content and sender identity rather than receiver identity, so honest nodes experience the same content-based delay distribution rather than tailored receiver-specific asymmetric quorums (unlike core `adversarial_async`, which uses receiver-specific fast subsets).
- **`AdaptivePhase2ByzantineNode` adapts from Round 2+ and is RB-silent on honest instances:** Round 1 uses the initial static whitebox target; `on_message` does not call `super().on_message(...)`, so corrupt nodes do not ECHO/READY honest Bracha RB instances (valid crash-silent Byzantine RB participation, weaker than an active RB-echoing adaptive adversary).
- **Prototype process isolation:** Single-process `asyncio` TCP execution serializes Ed25519 CPU across all $n$ nodes on one event loop; TPDS wall-clock benchmarks MUST use the multi-process mode (`run_multiprocess_tcp_atsa`, 1 OS process per node) in `prototype/tcp_atsa.py`.

---

## 3. Claimed Theoretical vs. Empirical Properties

> **Proof Status Notice:** Formal proofs for all properties labeled **Theorem-Claimed (Proof TODO)** below are intentionally left as author-owned placeholders in §4 and MUST be completed before manuscript submission; in code, these properties are currently verified empirically across the 10,000-run adversarial invariant suite and mutation tests.

| Property | Classification | Scope & Verification Basis |
| --- | --- | --- |
| **Strong Tree-Convex Validity** ($y_i \in \text{conv}_{\mathcal{T}}(X_H)$ for all $i \in H$) | **Theorem-Claimed (Proof TODO in §4)** | Deterministic algebraic invariant of `SafeArea`, `Project`, Phase-1 non-trigger pass-through, Bracha RB, and Witness verification; holds for arbitrary LLM outputs (even fully compromised/prompt-injected) and all adversaries with $f < n/3$. |
| **Edge Agreement** ($d_{\mathcal{T}}(y_i, y_j) \le 1$ for all $i, j \in H$) | **Theorem-Claimed (Proof TODO in §4)** | Deterministic diameter-halving contraction across $R = \lceil \log_2 D(\mathcal{T}) \rceil$ rounds using `ShallowCenter` tie-breaking. |
| **Termination** (all $i \in H$ decide in $R$ rounds) | **Theorem-Claimed (Proof TODO in §4)** | Guaranteed under asynchronous eventual delivery (including `ContentAdaptiveNetwork`) for $n \ge 3f + 1$. |
| **Non-Trigger Exact Fallback** | **Theorem-Claimed (Proof TODO in §4)** | When Phase-1 trigger fails ($|H_i| < 2$ or $\min_{u \in H_i} \text{depth}(u) \ge \tau$), $x'_i = x_i \in X_H \subseteq \text{conv}_{\mathcal{T}}(X_H)$ with $0$ Phase-1 refine calls. |
| **Lemma 3 Logical Call Bound** ($\le 2|H|$ logical LLM calls) | **Theorem-Claimed (Proof TODO in §4)** | Structural protocol bound ($\le 1$ `LLM_Init` + $\le 1$ `LLM_Refine` per honest node; $0$ Phase-2 LLM calls). |
| **Slack Tightness** ($|H_i| \ge 2$ possible iff $m \ge 2f + 2$) | **Theorem-Claimed (Proof TODO in §4)** | Verified constructively and via randomized tightness tests across $f \in \{1..5\}$ in `tests/test_invariants.py`. |
| **Semantic Accuracy (`CPD`, `Leaf_Acc`, $\Delta\text{CPD}$ vs. NR)** | **Empirical / Statistical** | Evaluated on preregistered Holdout corpora (RCAEval RE2, DBpedia 3-level) with experiment-wide FWER $\le 0.05$ gatekeeping on preregistered `confirmatory_models`. |
| **Cluster-Level Directional Luring Rate** under whitebox / 4-template prompt-injection persuasion | **Empirical / Statistical** | Measured strictly on triggered targeted-attack clusters (`sample_id` unit) with exact 95% Clopper–Pearson CIs (plus worst-case across the 4 prompt-injection templates). |
| **Empirical Token Overhead & HTTP Attempts** | **Empirical / Observational** | Reported descriptively (95% cluster bootstrap CI for token ratios; wire `http_attempts` including transient retries). |
| **Schema Sensitivity ($T_A$ vs. $T_B$)** | **Empirical / Structural** | Contrasts dual RCAEval taxonomies sharing identical telemetry and leaves. |

---

## 4. Formal Proof Placeholders (Author-Owned)

### Lemma 1 — SafeArea Non-Emptiness & Slack Tightness
<!-- TODO: Author to write formal proof of Lemma 1 (Tukey depth characterization on trees, |H_i| >= 1 for m >= 2f+1, |H_i| = 1 whenever m <= 2f+1, and tightness at m = 2f+2). -->

### Lemma 2 — Strong Tree-Convex Validity Preservation Across Phase 1 (Including Non-Trigger Pass-Through)
<!-- TODO: Author to write formal proof of Lemma 2 showing x'_i in conv_T(X_H) under both triggered projection (Project(T, x_hat, H_i) in H_i subseteq conv_T(X_H)) and non-trigger pass-through (x'_i = x_i in X_H subseteq conv_T(X_H)), even under arbitrary/prompt-injected LLM outputs. -->

### Lemma 3 — Trigger Suppression & Bounded Logical LLM Calls
<!-- TODO: Author to write formal proof of Lemma 3 showing that depth(LCA(X_H)) >= tau implies 0 Phase-1 triggers under trigger_spam, and total logical LLM calls <= 2|H| unconditionally. -->

### Theorem 1 — ATSA Safety, Edge Agreement, and Asynchronous Termination
<!-- TODO: Author to write formal proof of Theorem 1 combining Bracha RB, Witness quorum intersection, tree clique number omega(T) = 2, and ShallowCenter diameter contraction over R = ceil(log_2 D(T)) rounds. -->
