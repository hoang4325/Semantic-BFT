"""EXPLORATORY TPDS Prototype: Real asyncio TCP localhost + Ed25519 adapter reusing core HonestATSANode.

Implements the exact ``register_handler`` / ``send`` / ``broadcast`` / ``schedule_timer`` interface
expected by ``src.atsa.HonestATSANode`` with ZERO edits to ``src/atsa.py``, ``src/bracha_rb.py``,
``src/network.py``, or ``src/tree_ops.py``.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
from pathlib import Path
import struct
import sys
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.atsa import ATSAConfig, HonestATSANode, InitMessage, WitnessMessage
from src.bracha_rb import RBMessage
from src.tree_ops import RootedTree, distance, shallow_center, tree_convex_hull


def encode_atsa_message(msg: Any) -> dict[str, Any]:
    if isinstance(msg, InitMessage):
        return {"cls": "InitMessage", "v": str(msg.vertex), "e": str(msg.evidence)}
    if isinstance(msg, RBMessage):
        return {
            "cls": "RBMessage",
            "k": str(msg.kind),
            "t": int(msg.tag),
            "b": int(msg.broadcaster),
            "v": str(msg.value),
        }
    if isinstance(msg, WitnessMessage):
        return {
            "cls": "WitnessMessage",
            "r": int(msg.round_idx),
            "w": [[int(s), str(v)] for s, v in msg.witness],
        }
    raise TypeError(f"Unsupported ATSA message type for TCP wire encoding: {type(msg)!r}")


def decode_atsa_message(obj: Mapping[str, Any]) -> Any:
    cls = obj.get("cls")
    if cls == "InitMessage":
        return InitMessage(obj["v"], obj["e"])
    if cls == "RBMessage":
        return RBMessage(obj["k"], int(obj["t"]), int(obj["b"]), obj["v"])
    if cls == "WitnessMessage":
        return WitnessMessage(int(obj["r"]), tuple((int(s), str(v)) for s, v in obj["w"]))
    raise ValueError(f"Unknown wire message cls={cls!r}")


class TcpNetworkAdapter:
    """Asyncio localhost TCP + Ed25519 network implementing AsyncNetwork's handler/send/broadcast/timer API."""

    def __init__(
        self,
        num_nodes: int,
        injected_delay_ms: float = 0.0,
        enable_ed25519: bool = True,
    ) -> None:
        self.num_nodes = num_nodes
        self.injected_delay_sec = max(0.0, float(injected_delay_ms) / 1000.0)
        self.enable_ed25519 = bool(enable_ed25519)

        self._msg_handlers: dict[int, Callable[[int, Any], None]] = {}
        self._timer_handlers: dict[int, Callable[[Any], None] | None] = {}
        self._servers: dict[int, asyncio.AbstractServer] = {}
        self._ports: dict[int, int] = {}
        self._writers: dict[tuple[int, int], tuple[asyncio.StreamReader, asyncio.StreamWriter]] = {}
        self._conn_locks: dict[tuple[int, int], asyncio.Lock] = {}
        self._bg_tasks: set[asyncio.Task[Any]] = set()

        self._priv_keys: dict[int, Ed25519PrivateKey] = {}
        self._pub_keys: dict[int, Ed25519PublicKey] = {}
        if self.enable_ed25519:
            for nid in range(num_nodes):
                sk = Ed25519PrivateKey.generate()
                self._priv_keys[nid] = sk
                self._pub_keys[nid] = sk.public_key()

        # Telemetry
        self.messages_sent: int = 0
        self.messages_delivered: int = 0
        self.bytes_sent_tcp: int = 0
        self.sign_count: int = 0
        self.verify_count: int = 0
        self.forged_rejected: int = 0
        self.sign_time_sec: float = 0.0
        self.verify_time_sec: float = 0.0

    def register_handler(
        self,
        node_id: int,
        on_message: Callable[[int, Any], None],
        on_timer: Callable[[Any], None] | None = None,
    ) -> None:
        self._msg_handlers[node_id] = on_message
        self._timer_handlers[node_id] = on_timer

    async def start_servers(self) -> None:
        for nid in range(self.num_nodes):
            server = await asyncio.start_server(
                lambda r, w, rx=nid: self._handle_client(rx, r, w),
                host="127.0.0.1",
                port=0,
            )
            sock = server.sockets[0]
            self._ports[nid] = int(sock.getsockname()[1])
            self._servers[nid] = server

    async def close(self) -> None:
        for t in list(self._bg_tasks):
            t.cancel()
        if self._bg_tasks:
            await asyncio.gather(*self._bg_tasks, return_exceptions=True)
        self._bg_tasks.clear()
        for _r, w in list(self._writers.values()):
            try:
                w.close()
                await w.wait_closed()
            except Exception:
                pass
        self._writers.clear()
        for srv in self._servers.values():
            srv.close()
            await srv.wait_closed()
        self._servers.clear()

    def _sign_envelope(self, sender: int, body_bytes: bytes) -> str:
        if not self.enable_ed25519:
            return ""
        t0 = time.perf_counter()
        sig = self._priv_keys[sender].sign(body_bytes)
        self.sign_time_sec += time.perf_counter() - t0
        self.sign_count += 1
        return base64.b64encode(sig).decode("ascii")

    def verify_envelope(self, sender: int, body_bytes: bytes, sig_b64: str) -> bool:
        if not self.enable_ed25519:
            return True
        pub = self._pub_keys.get(sender)
        if pub is None:
            self.forged_rejected += 1
            return False
        t0 = time.perf_counter()
        try:
            sig = base64.b64decode(sig_b64.encode("ascii"))
            pub.verify(sig, body_bytes)
            ok = True
        except (InvalidSignature, ValueError):
            ok = False
            self.forged_rejected += 1
        self.verify_time_sec += time.perf_counter() - t0
        self.verify_count += 1
        return ok

    async def _handle_client(
        self,
        receiver_id: int,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            while True:
                hdr = await reader.readexactly(4)
                (length,) = struct.unpack("!I", hdr)
                raw = await reader.readexactly(length)
                env = json.loads(raw.decode("utf-8"))
                sender = int(env["s"])
                body_str = str(env["b"])
                sig_b64 = str(env.get("sig", ""))
                if not self.verify_envelope(sender, body_str.encode("utf-8"), sig_b64):
                    continue
                payload = decode_atsa_message(json.loads(body_str))
                self.messages_delivered += 1
                handler = self._msg_handlers.get(receiver_id)
                if handler is not None:
                    handler(sender, payload)
        except (asyncio.IncompleteReadError, ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            try:
                writer.close()
            except Exception:
                pass

    async def _deliver_tcp(self, sender: int, receiver: int, frame: bytes) -> None:
        if self.injected_delay_sec > 0.0:
            await asyncio.sleep(self.injected_delay_sec)
        key = (sender, receiver)
        lock = self._conn_locks.setdefault(key, asyncio.Lock())
        async with lock:
            pair = self._writers.get(key)
            if pair is None:
                port = self._ports[receiver]
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                pair = (reader, writer)
                self._writers[key] = pair
            _reader, writer = pair
            writer.write(frame)
            await writer.drain()

    def send(self, sender: int, receiver: int, msg: Any) -> float:
        body_str = json.dumps(encode_atsa_message(msg), ensure_ascii=False, separators=(",", ":"))
        sig_b64 = self._sign_envelope(sender, body_str.encode("utf-8"))
        env_bytes = json.dumps(
            {"s": int(sender), "b": body_str, "sig": sig_b64},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        frame = struct.pack("!I", len(env_bytes)) + env_bytes
        self.messages_sent += 1
        self.bytes_sent_tcp += len(frame)
        task = asyncio.create_task(self._deliver_tcp(sender, receiver, frame))
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return 0.0

    def broadcast(
        self,
        sender: int,
        msg: Any,
        targets: Sequence[int] | Iterable[int] | None = None,
    ) -> None:
        dests = range(self.num_nodes) if targets is None else targets
        for rx in dests:
            self.send(sender, rx, msg)

    def schedule_timer(self, node_id: int, delay: float, payload: Any) -> float:
        async def _fire() -> None:
            if delay > 0.0:
                await asyncio.sleep(float(delay))
            th = self._timer_handlers.get(node_id)
            if th is not None:
                th(payload)

        task = asyncio.create_task(_fire())
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return float(delay)


async def run_tcp_atsa_benchmark(
    n: int,
    f: int,
    *,
    injected_delay_ms: float = 2.0,
    enable_ed25519: bool = True,
    seed: int = 42,
    timeout_sec: float = 30.0,
) -> dict[str, Any]:
    """Run real localhost TCP + Ed25519 ATSA using untouched ``HonestATSANode`` and measure wall-clock."""
    tree = RootedTree(
        vertices={"ROOT", "A", "B", "A/1", "A/2", "B/1", "B/2"},
        edges=[
            ("ROOT", "A"),
            ("ROOT", "B"),
            ("A", "A/1"),
            ("A", "A/2"),
            ("B", "B/1"),
            ("B", "B/2"),
        ],
        root="ROOT",
    )
    honest_ids = tuple(range(n - f))
    leaves = ("A/1", "A/2", "B/1", "B/2")
    honest_inputs = {hid: leaves[i % len(leaves)] for i, hid in enumerate(honest_ids)}
    hull = tree_convex_hull(tree, honest_inputs.values())

    cfg = ATSAConfig(
        n=n,
        f=f,
        tau=2,
        wait_mode="strict",
        scheduler_mode="adversarial_async",
        seed=seed,
        use_phase1=True,
        enable_projection=True,
    )
    adapter = TcpNetworkAdapter(
        num_nodes=n,
        injected_delay_ms=injected_delay_ms,
        enable_ed25519=enable_ed25519,
    )
    await adapter.start_servers()
    nodes: dict[int, HonestATSANode] = {}
    try:
        for hid in honest_ids:
            nd = HonestATSANode(
                node_id=hid,
                tree=tree,
                config=cfg,
                network=adapter,  # type: ignore[arg-type]
                initial_vertex=honest_inputs[hid],
                evidence=f"tcp_proto_ev_{hid}",
                refine_fn=lambda t_obj, H_i, _E, _rng: shallow_center(t_obj, H_i),
                refine_seed=seed + hid,
            )
            nodes[hid] = nd
            adapter.register_handler(hid, nd.on_message, nd.on_timer)

        t0 = time.perf_counter()
        for nd in nodes.values():
            nd.start()

        deadline = t0 + timeout_sec
        while not all(nd.decided for nd in nodes.values()):
            if time.perf_counter() > deadline:
                raise TimeoutError(f"TCP ATSA prototype timed out at n={n}, f={f}.")
            await asyncio.sleep(0.005)
        wall_sec = time.perf_counter() - t0
    finally:
        await adapter.close()

    decs = [nd.decision for nd in nodes.values()]
    safety_viol = any(y not in hull for y in decs)
    agree_viol = any(distance(tree, y1, y2) > 1 for y1 in decs for y2 in decs)
    return {
        "label": "EXPLORATORY_TCP_PROTOTYPE",
        "n": n,
        "f": f,
        "injected_delay_ms": injected_delay_ms,
        "enable_ed25519": enable_ed25519,
        "all_decided": all(nd.decided for nd in nodes.values()),
        "safety_viol": safety_viol,
        "agree_viol": agree_viol,
        "wall_clock_sec": round(wall_sec, 4),
        "messages_sent": adapter.messages_sent,
        "messages_delivered": adapter.messages_delivered,
        "bytes_sent_tcp": adapter.bytes_sent_tcp,
        "ed25519_sign_count": adapter.sign_count,
        "ed25519_verify_count": adapter.verify_count,
        "ed25519_sign_time_sec": round(adapter.sign_time_sec, 5),
        "ed25519_verify_time_sec": round(adapter.verify_time_sec, 5),
        "ed25519_total_crypto_ms": round(1000.0 * (adapter.sign_time_sec + adapter.verify_time_sec), 3),
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EXPLORATORY asyncio TCP + Ed25519 ATSA prototype.")
    parser.add_argument("--n-values", type=str, default="4,7,10,16")
    parser.add_argument("--delay-ms", type=float, default=2.0)
    parser.add_argument("--out", type=str, default="results/exploratory_scalability/tcp_prototype_results.json")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    n_vals = [int(x.strip()) for x in args.n_values.split(",") if x.strip()]
    results = []
    for n in n_vals:
        f = max(0, (n - 2) // 3)
        res = asyncio.run(run_tcp_atsa_benchmark(n, f, injected_delay_ms=args.delay_ms))
        results.append(res)
        print(
            f"[tcp_proto] n={n:2d} f={f} | wall={res['wall_clock_sec']*1000:.1f}ms | "
            f"msgs={res['messages_sent']} | bytes={res['bytes_sent_tcp']} | "
            f"ed25519_cpu={res['ed25519_total_crypto_ms']:.1f}ms | safety_viol={res['safety_viol']}",
            flush=True,
        )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
