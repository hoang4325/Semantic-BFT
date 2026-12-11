"""Tests for Package 5 exploratory scalability benchmark and asyncio TCP + Ed25519 prototype."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from prototype.tcp_atsa import (
    TcpNetworkAdapter,
    run_multiprocess_tcp_atsa,
    run_tcp_atsa_benchmark,
)
from scripts.exp_scalability import fit_log_log_exponent, run_scalability_experiment


def test_exploratory_scalability_script_and_log_log_fit(tmp_path: Path) -> None:
    """Verify InstrumentedNetwork counts messages/bytes by kind & phase and fits scaling exponents."""
    out_dir = tmp_path / "scalability"
    summary = run_scalability_experiment(
        n_values=(4, 7, 10),
        num_seeds=3,
        attacks=("crash_silent", "equivocation"),
        out_dir=out_dir,
    )
    assert summary["label"] == "EXPLORATORY_NOT_PREREGISTERED"
    assert summary["safety_violations"] == 0
    assert summary["agreement_violations"] == 0
    assert Path(summary["csv_path"]).is_file()
    assert Path(summary["figure_pdf"]).is_file()
    assert Path(summary["figure_png"]).is_file()

    # Check CSV has explicit virtual_time_units (not wall-clock) and sim_cpu_time_sec separately
    csv_header = Path(summary["csv_path"]).read_text(encoding="utf-8").splitlines()[0].split(",")
    for col in (
        "label",
        "encoding_spec",
        "msg_INIT",
        "msg_VAL",
        "msg_ECHO",
        "msg_READY",
        "msg_WITNESS",
        "bytes_phase1",
        "bytes_phase2",
        "rounds_R",
        "virtual_time_units",
        "sim_cpu_time_sec",
    ):
        assert col in csv_header

    # Bracha RB over n broadcasters scales roughly super-quadratically (beta > 2.0)
    eq_exp = summary["scaling_exponents_log_log"]["tight_n_eq_3f_plus_1/equivocation"]["messages_total"]
    assert eq_exp["exponent"] > 2.0
    assert eq_exp["ci_low"] <= eq_exp["exponent"] <= eq_exp["ci_high"]

    # Unit check on exact cubic data
    cubic = fit_log_log_exponent([4, 7, 10, 13, 16], [n**3 for n in (4, 7, 10, 13, 16)])
    assert abs(cubic["exponent"] - 3.0) < 1e-3


def test_tcp_ed25519_prototype_reuses_core_honest_node_and_rejects_forged_sigs() -> None:
    """Verify real localhost TCP + Ed25519 adapter achieves agreement/validity and drops forged signatures."""
    # 1. Verify Ed25519 signature rejection on tampered payload
    adapter = TcpNetworkAdapter(num_nodes=4, enable_ed25519=True)
    body = b'{"cls":"InitMessage","v":"A/1","e":"ok"}'
    valid_sig = adapter._sign_envelope(0, body)
    assert adapter.verify_envelope(0, body, valid_sig) is True
    assert adapter.verify_envelope(0, b'{"cls":"InitMessage","v":"B/2","e":"forged"}', valid_sig) is False
    assert adapter.verify_envelope(1, body, valid_sig) is False  # wrong sender pubkey
    assert adapter.forged_rejected == 2

    # 2. Run real localhost TCP + Ed25519 ATSA at n=5, f=1 and n=7, f=1 (single-process mode)
    for n, f in ((5, 1), (7, 1)):
        res = asyncio.run(run_tcp_atsa_benchmark(n=n, f=f, injected_delay_ms=1.0, enable_ed25519=True))
        assert res["execution_mode"] == "single_process_serialized_crypto"
        assert res["num_os_processes"] == 1
        assert res["all_decided"] is True
        assert res["safety_viol"] is False
        assert res["agree_viol"] is False
        assert res["wall_clock_sec"] > 0.0
        assert res["ed25519_sign_count"] == res["messages_sent"]
        assert res["ed25519_verify_count"] >= res["messages_delivered"]
        assert res["bytes_sent_tcp"] > 0


def test_multiprocess_tcp_ed25519_prototype() -> None:
    """Verify TRUE 1-OS-process-per-node TCP + Ed25519 ATSA prototype achieves safety & agreement."""
    res = run_multiprocess_tcp_atsa(n=5, f=1, injected_delay_ms=1.0, enable_ed25519=True, seed=42)
    assert res["execution_mode"] == "multiprocess_distributed"
    assert res["num_os_processes"] == 4
    assert res["all_decided"] is True
    assert res["safety_viol"] is False
    assert res["agree_viol"] is False
    assert res["wall_clock_sec"] > 0.0
    assert res["messages_sent"] > 0
    assert res["bytes_sent_tcp"] > 0
    assert res["ed25519_sign_count"] == res["messages_sent"]
    assert res["ed25519_verify_count"] >= res["messages_delivered"]
    assert res["ed25519_max_node_crypto_ms"] <= res["ed25519_sum_crypto_ms"] + 1e-6
