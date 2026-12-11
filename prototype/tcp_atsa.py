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
import multiprocessing as mp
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
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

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
        "execution_mode": "single_process_serialized_crypto",
        "num_os_processes": 1,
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


class _SingleProcessNodeTcpAdapter:
    """Single-node asyncio TCP + Ed25519 network adapter owned by one dedicated OS process."""

    def __init__(
        self,
        node_id: int,
        num_nodes: int,
        priv_key: Ed25519PrivateKey | None,
        injected_delay_ms: float = 2.0,
        enable_ed25519: bool = True,
    ) -> None:
        self.node_id = node_id
        self.num_nodes = num_nodes
        self.priv_key = priv_key
        self.injected_delay_sec = max(0.0, float(injected_delay_ms) / 1000.0)
        self.enable_ed25519 = bool(enable_ed25519)

        self._msg_handler: Callable[[int, Any], None] | None = None
        self._timer_handler: Callable[[Any], None] | None = None
        self._server: asyncio.AbstractServer | None = None
        self.listen_port: int = 0
        self._peer_ports: dict[int, int] = {}
        self._peer_pub_keys: dict[int, Ed25519PublicKey] = {}
        self._writers: dict[int, tuple[asyncio.StreamReader, asyncio.StreamWriter]] = {}
        self._conn_locks: dict[int, asyncio.Lock] = {}
        self._bg_tasks: set[asyncio.Task[Any]] = set()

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
        if node_id != self.node_id:
            raise ValueError(f"Expected node_id={self.node_id}, got {node_id}")
        self._msg_handler = on_message
        self._timer_handler = on_timer

    def configure_peers(self, peer_ports: Mapping[int, int], peer_pub_raw: Mapping[int, bytes]) -> None:
        self._peer_ports = {int(k): int(v) for k, v in peer_ports.items()}
        self._peer_pub_keys = (
            {int(k): Ed25519PublicKey.from_public_bytes(v) for k, v in peer_pub_raw.items()}
            if self.enable_ed25519
            else {}
        )

    async def start_server(self) -> int:
        self._server = await asyncio.start_server(
            self._handle_client,
            host="127.0.0.1",
            port=0,
        )
        sock = self._server.sockets[0]
        self.listen_port = int(sock.getsockname()[1])
        return self.listen_port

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
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    def _sign_envelope(self, body_bytes: bytes) -> str:
        if not self.enable_ed25519 or self.priv_key is None:
            return ""
        t0 = time.perf_counter()
        sig = self.priv_key.sign(body_bytes)
        self.sign_time_sec += time.perf_counter() - t0
        self.sign_count += 1
        return base64.b64encode(sig).decode("ascii")

    def _verify_envelope(self, sender: int, body_bytes: bytes, sig_b64: str) -> bool:
        if not self.enable_ed25519:
            return True
        pub = self._peer_pub_keys.get(sender)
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
                if not self._verify_envelope(sender, body_str.encode("utf-8"), sig_b64):
                    continue
                payload = decode_atsa_message(json.loads(body_str))
                self.messages_delivered += 1
                if self._msg_handler is not None:
                    self._msg_handler(sender, payload)
        except (asyncio.IncompleteReadError, ConnectionResetError, OSError, asyncio.CancelledError):
            pass
        finally:
            try:
                writer.close()
            except Exception:
                pass

    async def _deliver_tcp(self, receiver: int, frame: bytes) -> None:
        port = self._peer_ports.get(receiver)
        if port is None:
            return
        if self.injected_delay_sec > 0.0:
            await asyncio.sleep(self.injected_delay_sec)
        lock = self._conn_locks.setdefault(receiver, asyncio.Lock())
        async with lock:
            pair = self._writers.get(receiver)
            if pair is None:
                last_exc: Exception | None = None
                for _attempt in range(5):
                    try:
                        reader, writer = await asyncio.open_connection("127.0.0.1", port)
                        pair = (reader, writer)
                        self._writers[receiver] = pair
                        last_exc = None
                        break
                    except OSError as exc:
                        last_exc = exc
                        await asyncio.sleep(0.01)
                if pair is None:
                    if last_exc is not None:
                        return
                    return
            _reader, writer = pair
            try:
                writer.write(frame)
                await writer.drain()
            except OSError:
                return

    def send(self, sender: int, receiver: int, msg: Any) -> float:
        if receiver not in self._peer_ports:
            return 0.0
        body_str = json.dumps(encode_atsa_message(msg), ensure_ascii=False, separators=(",", ":"))
        sig_b64 = self._sign_envelope(body_str.encode("utf-8"))
        env_bytes = json.dumps(
            {"s": int(sender), "b": body_str, "sig": sig_b64},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        frame = struct.pack("!I", len(env_bytes)) + env_bytes
        self.messages_sent += 1
        self.bytes_sent_tcp += len(frame)
        task = asyncio.create_task(self._deliver_tcp(receiver, frame))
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
            if self._timer_handler is not None:
                self._timer_handler(payload)

        task = asyncio.create_task(_fire())
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return float(delay)


def _mp_node_worker(
    node_id: int,
    n: int,
    f: int,
    initial_vertex: str,
    injected_delay_ms: float,
    enable_ed25519: bool,
    seed: int,
    timeout_sec: float,
    ready_queue: Any,
    peer_info_queue: Any,
    result_queue: Any,
    shutdown_event: Any,
) -> None:
    """Top-level spawn-safe OS worker running one untouched ``HonestATSANode`` over localhost TCP."""

    async def _run() -> None:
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
        priv = Ed25519PrivateKey.generate() if enable_ed25519 else None
        pub_raw = (
            priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
            if priv is not None
            else b""
        )
        adapter = _SingleProcessNodeTcpAdapter(
            node_id=node_id,
            num_nodes=n,
            priv_key=priv,
            injected_delay_ms=injected_delay_ms,
            enable_ed25519=enable_ed25519,
        )
        port = await adapter.start_server()
        ready_queue.put((node_id, port, pub_raw))

        # Wait for parent to distribute full (peer_ports, peer_pub_raw) directory.
        peer_ports, peer_pub_raw = await asyncio.to_thread(peer_info_queue.get, True, timeout_sec)
        adapter.configure_peers(peer_ports, peer_pub_raw)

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
        nd = HonestATSANode(
            node_id=node_id,
            tree=tree,
            config=cfg,
            network=adapter,  # type: ignore[arg-type]
            initial_vertex=initial_vertex,
            evidence=f"mp_tcp_proto_ev_{node_id}",
            refine_fn=lambda t_obj, H_i, _E, _rng: shallow_center(t_obj, H_i),
            refine_seed=seed + node_id,
        )
        adapter.register_handler(node_id, nd.on_message, nd.on_timer)

        try:
            t0 = time.perf_counter()
            nd.start()
            deadline = t0 + timeout_sec
            while not nd.decided:
                if time.perf_counter() > deadline:
                    result_queue.put(
                        {"node_id": node_id, "error": f"Timeout after {timeout_sec}s"}
                    )
                    return
                await asyncio.sleep(0.005)
            node_wall = time.perf_counter() - t0
            result_queue.put(
                {
                    "node_id": node_id,
                    "decided": True,
                    "decision": nd.decision,
                    "node_wall_sec": node_wall,
                    "messages_sent": adapter.messages_sent,
                    "messages_delivered": adapter.messages_delivered,
                    "bytes_sent_tcp": adapter.bytes_sent_tcp,
                    "sign_count": adapter.sign_count,
                    "verify_count": adapter.verify_count,
                    "sign_time_sec": adapter.sign_time_sec,
                    "verify_time_sec": adapter.verify_time_sec,
                    "forged_rejected": adapter.forged_rejected,
                }
            )
            # Keep TCP server open until all honest peers finish deciding.
            shut_deadline = time.perf_counter() + min(10.0, timeout_sec)
            while not shutdown_event.is_set() and time.perf_counter() < shut_deadline:
                await asyncio.sleep(0.01)
        finally:
            await adapter.close()

    asyncio.run(_run())


def run_multiprocess_tcp_atsa(
    n: int,
    f: int,
    *,
    injected_delay_ms: float = 2.0,
    enable_ed25519: bool = True,
    seed: int = 42,
    timeout_sec: float = 30.0,
) -> dict[str, Any]:
    """Run TRUE multi-process localhost TCP + Ed25519 ATSA (1 dedicated OS process per honest node).

    Unlike ``run_tcp_atsa_benchmark`` (single Python event loop serializing Ed25519 CPU across all nodes),
    each honest node runs in its own OS process with parallel Ed25519 signing/verification and real
    inter-process TCP sockets, while still reusing untouched ``src.atsa.HonestATSANode``.
    """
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

    ctx = mp.get_context("spawn")
    ready_q = ctx.Queue()
    result_q = ctx.Queue()
    peer_queues = {hid: ctx.Queue() for hid in honest_ids}
    shutdown_evt = ctx.Event()
    procs: list[Any] = []

    try:
        for hid in honest_ids:
            p = ctx.Process(
                target=_mp_node_worker,
                args=(
                    hid,
                    n,
                    f,
                    honest_inputs[hid],
                    injected_delay_ms,
                    enable_ed25519,
                    seed,
                    timeout_sec,
                    ready_q,
                    peer_queues[hid],
                    result_q,
                    shutdown_evt,
                ),
            )
            p.start()
            procs.append(p)

        peer_ports: dict[int, int] = {}
        peer_pub_raw: dict[int, bytes] = {}
        for _ in honest_ids:
            nid, port, pub_raw = ready_q.get(timeout=timeout_sec)
            peer_ports[int(nid)] = int(port)
            peer_pub_raw[int(nid)] = bytes(pub_raw)

        t0 = time.perf_counter()
        for hid in honest_ids:
            peer_queues[hid].put((peer_ports, peer_pub_raw))

        node_results: list[dict[str, Any]] = []
        for _ in honest_ids:
            res = result_q.get(timeout=timeout_sec)
            if "error" in res:
                raise TimeoutError(f"Node {res['node_id']} failed: {res['error']}")
            node_results.append(res)
        parent_wall_sec = time.perf_counter() - t0
    finally:
        shutdown_evt.set()
        for p in procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=2.0)

    decs = [r["decision"] for r in node_results]
    safety_viol = any(y not in hull for y in decs)
    agree_viol = any(distance(tree, y1, y2) > 1 for y1 in decs for y2 in decs)
    max_node_wall = max(float(r["node_wall_sec"]) for r in node_results)
    per_node_crypto_ms = [
        1000.0 * (float(r["sign_time_sec"]) + float(r["verify_time_sec"]))
        for r in node_results
    ]
    return {
        "label": "EXPLORATORY_TCP_PROTOTYPE",
        "execution_mode": "multiprocess_distributed",
        "num_os_processes": len(honest_ids),
        "n": n,
        "f": f,
        "injected_delay_ms": injected_delay_ms,
        "enable_ed25519": enable_ed25519,
        "all_decided": all(bool(r.get("decided")) for r in node_results),
        "safety_viol": safety_viol,
        "agree_viol": agree_viol,
        "wall_clock_sec": round(max_node_wall, 4),
        "parent_wall_clock_sec": round(parent_wall_sec, 4),
        "messages_sent": sum(int(r["messages_sent"]) for r in node_results),
        "messages_delivered": sum(int(r["messages_delivered"]) for r in node_results),
        "bytes_sent_tcp": sum(int(r["bytes_sent_tcp"]) for r in node_results),
        "ed25519_sign_count": sum(int(r["sign_count"]) for r in node_results),
        "ed25519_verify_count": sum(int(r["verify_count"]) for r in node_results),
        "ed25519_max_node_crypto_ms": round(max(per_node_crypto_ms), 3),
        "ed25519_sum_crypto_ms": round(sum(per_node_crypto_ms), 3),
        "ed25519_total_crypto_ms": round(max(per_node_crypto_ms), 3),
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EXPLORATORY asyncio TCP + Ed25519 ATSA prototype.")
    parser.add_argument("--n-values", type=str, default="4,7,10,16")
    parser.add_argument("--delay-ms", type=float, default=2.0)
    parser.add_argument(
        "--mode",
        type=str,
        choices=("multiprocess", "single_process", "both"),
        default="multiprocess",
        help="Execution mode: true 1-OS-process-per-node ('multiprocess'), single-process ('single_process'), or 'both'.",
    )
    parser.add_argument("--out", type=str, default="results/exploratory_scalability/tcp_prototype_results.json")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    n_vals = [int(x.strip()) for x in args.n_values.split(",") if x.strip()]
    results = []
    modes = ("single_process", "multiprocess") if args.mode == "both" else (args.mode,)
    for mode in modes:
        for n in n_vals:
            f = max(0, (n - 2) // 3)
            if mode == "multiprocess":
                res = run_multiprocess_tcp_atsa(n, f, injected_delay_ms=args.delay_ms)
            else:
                res = asyncio.run(run_tcp_atsa_benchmark(n, f, injected_delay_ms=args.delay_ms))
            results.append(res)
            print(
                f"[tcp_proto:{res['execution_mode']}] n={n:2d} f={f} procs={res['num_os_processes']} | "
                f"wall={res['wall_clock_sec']*1000:.1f}ms | "
                f"msgs={res['messages_sent']} | bytes={res['bytes_sent_tcp']} | "
                f"ed25519_crit_cpu={res['ed25519_total_crypto_ms']:.1f}ms | safety_viol={res['safety_viol']}",
                flush=True,
            )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
