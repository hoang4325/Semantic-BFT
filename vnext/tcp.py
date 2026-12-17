"""Real loopback TCP, one spawned participant per process, trusted scheduling relay.

Control headers belong to the harness. Only signed binary envelopes carry protocol
data. Never unpickle traffic from TCP. Keep serving until the relay proves drain.
"""

import heapq
import multiprocessing as mp
import secrets
import socket
import struct
import time
from contextlib import ExitStack
from random import Random

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from .bench import evaluate, faults, generated, inspect_node, pack, peak, unpack
from .core import MAX_FRAME, Node

HEADER = struct.Struct("!16sBBI")
LENGTH = struct.Struct("!I")
BATCH = 128
MAX_PACKETS = 1_200_000
STOP = 0xFFFFFFFF


def seal(key, session, i, j, seq, msg):
    body = HEADER.pack(session, i, j, seq) + pack(msg)
    raw = key.sign(body) + body
    if len(raw) > MAX_FRAME:
        raise ValueError("frame too large")
    return raw


def decode(keys, session, j, seen, raw):
    if not 64 + HEADER.size < len(raw) <= MAX_FRAME:
        raise ValueError("invalid length")
    body = raw[64:]
    nonce, i, dst, seq = HEADER.unpack_from(body)
    if (
        nonce != session
        or dst != j
        or i >= len(keys)
        or seq >= MAX_PACKETS
        or (i, seq) in seen
    ):
        raise ValueError("wrong context or replay")
    keys[i].verify(raw[:64], body)
    msg = unpack(body[HEADER.size :])
    seen.add((i, seq))
    return i, msg


def read_exact(s, n):
    if n > MAX_FRAME:
        raise ValueError("frame too large")
    buf = bytearray()
    while len(buf) < n:
        data = s.recv(n - len(buf))
        if not data:
            raise EOFError("TCP peer closed")
        buf.extend(data)
    return bytes(buf)


def number(s):
    return LENGTH.unpack(read_exact(s, 4))[0]


class Outbox:
    def __init__(self, c, key, nonce, i):
        self.n = c.n
        self.key = key
        self.nonce = nonce
        self.i = i
        self.seq = 0
        self.batch = []

    def send(self, i, j, msg):
        if i != self.i or self.seq >= MAX_PACKETS:
            raise ValueError("worker outbound limit")
        raw = seal(self.key, self.nonce, i, j, self.seq, msg)
        self.batch.append(LENGTH.pack(len(raw)) + raw)
        self.seq += 1

    def broadcast(self, i, msg):
        for j in range(self.n):
            self.send(i, j, msg)


def worker(c, i, address, nonce, pipe):
    key = Ed25519PrivateKey.generate()
    with socket.create_connection(address, timeout=60) as s:
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.sendall(nonce + bytes([i]))
        pipe.send(key.public_key().public_bytes_raw())
        keys = [Ed25519PublicKey.from_public_bytes(b) for b in pipe.recv()]
        net = Outbox(c, key, nonce, i)
        t, xs, _ = generated(c)
        node = Node(c, t, net, i, xs[i]) if i < c.h else None
        seen = set()
        rejected = 0
        first = True
        cpu = time.process_time()
        while True:
            count = number(s)
            if count == STOP:
                break
            if count > BATCH:
                raise ValueError("oversize delivery batch")
            if first:
                first = False
                if node:
                    node.start()
                else:
                    for j, msg in faults(c, t, i):
                        net.send(i, j, msg)
            for _ in range(count):
                raw = read_exact(s, number(s))
                try:
                    sender, msg = decode(keys, nonce, i, seen, raw)
                except (ValueError, InvalidSignature, RecursionError):
                    rejected += 1
                    continue
                if node:
                    node.on_message(sender, msg)
            s.sendall(
                bytes([bool(node and node.decided)])
                + LENGTH.pack(len(net.batch))
                + b"".join(net.batch)
            )
            net.batch.clear()
        pipe.send(
            (
                inspect_node(node) if node else None,
                time.process_time() - cpu,
                peak(),
                rejected,
            )
        )
        pipe.close()


def run_tcp(c, timeout=120, trace=None):
    if c.variant in {"krum", "tm", "bla"}:
        raise ValueError("TCP profile requires lightweight workers")
    # Include the faulty script and all admitted RB traffic before spawning.
    rounds = (max(1, c.diameter) - 1).bit_length() + int(c.variant == "rb_llm")
    upper = c.h * c.n * (1 + 2 * rounds * (c.n + 1)) + c.f * c.h * (8 + 3 * rounds)
    if c.fault == "silent":
        upper = c.h * c.n * (1 + 2 * rounds * (c.h + 1))
    if upper > MAX_PACKETS:
        raise ValueError("choose smaller diameter or n for TCP packet budget")
    context = mp.get_context("spawn")
    start = time.perf_counter()
    cpu = time.process_time()
    nonce = secrets.token_bytes(16)
    with ExitStack() as stack:
        server = stack.enter_context(socket.socket())
        server.bind(("127.0.0.1", 0))
        server.listen(c.n)
        server.settimeout(30)
        processes = []
        pipes = []

        def cleanup():
            for p in processes:
                p.join(0.25)
                if p.is_alive():
                    p.terminate()
                    p.join(3)

        stack.callback(cleanup)
        for i in range(c.n):
            parent, child = context.Pipe()
            pipes.append(stack.enter_context(parent))
            p = context.Process(
                target=worker, args=(c, i, server.getsockname(), nonce, child)
            )
            p.start()
            processes.append(p)
            child.close()
        channels = {}
        for _ in processes:
            s = stack.enter_context(server.accept()[0])
            s.settimeout(30)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            hello = read_exact(s, 17)
            if hello[:16] != nonce or hello[16] >= c.n or hello[16] in channels:
                raise ValueError("worker handshake")
            channels[hello[16]] = s

        def report(p):
            if not p.poll(30):
                raise TimeoutError("worker control timeout")
            return p.recv()

        keys = [report(p) for p in pipes]
        for p in pipes:
            p.send(keys)
        result = relay(c, channels, nonce, timeout, trace)
        for s in channels.values():
            s.sendall(LENGTH.pack(STOP))
        reports = [report(p) for p in pipes]
        for p in processes:
            p.join(5)
            if p.exitcode != 0:
                raise RuntimeError("worker exit")
        stats = [r[0] for r in reports[: c.h]]
        times = result.pop("times")
        return dict(
            mode="tcp",
            clock="wall",
            nodes=stats,
            wall_s=time.perf_counter() - start,
            cpu_s=time.process_time() - cpu + sum(r[1] for r in reports),
            peak_rss_bytes=peak() + sum(r[2] for r in reports),
            bad_frames=sum(r[3] for r in reports),
            **result,
            **evaluate(c, *generated(c), stats, times),
        )


def relay(c, channels, nonce, timeout, trace):
    """A cut is the end of a relay batch. Pending deliveries are drained after decision."""
    rng = Random(c.seed)
    events = []
    start = time.perf_counter()
    times = {}
    cutoff = None
    totals = {"sent": 0, "delivered": 0, "honest": 0, "bytes": 0, "honest_bytes": 0}

    def snapshot():
        return dict(**totals, ms=1000 * (time.perf_counter() - start))

    initial = True
    while initial or events:
        now = time.perf_counter()
        if now - start > timeout:
            raise TimeoutError("relay watchdog")
        if initial:
            batches = {i: [] for i in range(c.n)}
            initial = False
        else:
            if events[0][0] > now:
                time.sleep(events[0][0] - now)
            now = time.perf_counter()
            batches = {}
            while events and events[0][0] <= now:
                _, _, j, raw = events[0]
                if len(batches.setdefault(j, [])) >= BATCH:
                    break
                heapq.heappop(events)
                batches[j].append(LENGTH.pack(len(raw)) + raw)
                if trace is not None:
                    _, sender, _, _ = HEADER.unpack_from(raw, 64)
                    trace.append([sender, j, raw[64 + HEADER.size :].decode()])
                totals["delivered"] += 1
        for i, batch in batches.items():
            channels[i].sendall(LENGTH.pack(len(batch)) + b"".join(batch))
        for i in batches:
            s = channels[i]
            if read_exact(s, 1) == b"\x01":
                times.setdefault(i, 1000 * (time.perf_counter() - start))
            count = number(s)
            if count > MAX_PACKETS or totals["sent"] + count > MAX_PACKETS:
                raise ValueError("relay packet budget")
            for _ in range(count):
                raw = read_exact(s, number(s))
                run, sender, j, _ = HEADER.unpack_from(raw, 64)
                if run != nonce or sender != i or j >= c.n:
                    raise ValueError("routing mismatch")
                delay = (c.delay + c.jitter * rng.random()) / 1000
                heapq.heappush(
                    events, (time.perf_counter() + delay, totals["sent"], j, raw)
                )
                totals["sent"] += 1
                totals["bytes"] += len(raw) + 4
                if i < c.h:
                    totals["honest"] += 1
                    totals["honest_bytes"] += len(raw) + 4
        if cutoff is None and len(times) == c.h:
            cutoff = snapshot()
    return {"cutoff": cutoff, "drain": snapshot(), "times": list(times.values())}


def replay_tcp(c, trace):
    """Replay the relay's accepted traffic order offline, excluding timing and signing."""
    from collections import Counter

    sent = Counter()

    class Sink:
        def broadcast(self, i, msg):
            for j in range(c.n):
                sent[i, j, pack(msg)] += 1

    tree, xs, _ = generated(c)
    nodes = [Node(c, tree, Sink(), i, x) for i, x in enumerate(xs)]
    for node in nodes:
        node.start()
    for i in range(c.h, c.n):
        for j, msg in faults(c, tree, i):
            sent[i, j, pack(msg)] += 1
    for i, j, payload in trace:
        raw = payload.encode()
        if sent[i, j, raw] <= 0:
            raise ValueError("unexpected delivery")
        sent[i, j, raw] -= 1
        if j < c.h:
            nodes[j].on_message(i, unpack(raw))
    if any(sent.values()):
        raise ValueError("incomplete trace")
    return list(map(inspect_node, nodes))
