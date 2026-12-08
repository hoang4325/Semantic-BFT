"""Discrete-event asynchronous network simulator with deterministic seed replay."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import random
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence

SchedulerMode = Literal["random_async", "adversarial_async"]
MessageHandler = Callable[[int, Any], None]
TimerHandler = Callable[[Any], None]


@dataclass(frozen=True, slots=True)
class TraceEvent:
    """Optional record of a delivered network message or timer."""

    time: float
    kind: Literal["msg", "timer"]
    sender: int
    receiver: int
    payload: Any


class AsyncNetwork:
    """Priority-queue discrete-event simulator over virtual time.

    Guarantees 100% deterministic replay from ``seed``. Supports:
    - ``random_async``: finite positive delays sampled uniformly from ``honest_delay_range``.
    - ``adversarial_async``: prioritizes all ``f`` Byzantine senders (tiny delay in
      ``byzantine_delay_range``) ahead of honest senders, applies per-receiver
      fast/slow skew across honest senders to force worst-case ``(n - f)`` quorums
      containing all Byzantine messages, and supports equivocating sends.
    """

    def __init__(
        self,
        num_nodes: int,
        seed: int = 0,
        scheduler_mode: SchedulerMode = "random_async",
        byzantine_ids: Iterable[int] = (),
        honest_delay_range: tuple[float, float] = (1.0, 20.0),
        byzantine_delay_range: tuple[float, float] = (1e-6, 1e-4),
        record_trace: bool = False,
    ) -> None:
        if num_nodes < 1:
            raise ValueError(f"num_nodes must be >= 1, got {num_nodes}.")
        if scheduler_mode not in ("random_async", "adversarial_async"):
            raise ValueError(f"Unknown scheduler_mode: {scheduler_mode!r}.")

        h_lo, h_hi = float(honest_delay_range[0]), float(honest_delay_range[1])
        b_lo, b_hi = float(byzantine_delay_range[0]), float(byzantine_delay_range[1])
        if not (0.0 < h_lo <= h_hi):
            raise ValueError(f"Invalid honest_delay_range: {honest_delay_range}.")
        if not (0.0 < b_lo <= b_hi):
            raise ValueError(f"Invalid byzantine_delay_range: {byzantine_delay_range}.")

        byz_set = frozenset(byzantine_ids)
        for bid in byz_set:
            if not (0 <= bid < num_nodes):
                raise ValueError(f"Byzantine node id {bid} out of range [0, {num_nodes}).")

        self.num_nodes: int = num_nodes
        self.seed: int = seed
        self.scheduler_mode: SchedulerMode = scheduler_mode
        self.byzantine_ids: frozenset[int] = byz_set
        self.honest_delay_range: tuple[float, float] = (h_lo, h_hi)
        self.byzantine_delay_range: tuple[float, float] = (b_lo, b_hi)
        self.record_trace: bool = record_trace

        self._rng: random.Random = random.Random(seed)
        self._queue: list[tuple[float, int, int, int, int, Any]] = []
        self._seq: int = 0
        self.now: float = 0.0
        self.messages_sent: int = 0
        self.messages_delivered: int = 0
        self.timers_fired: int = 0
        self.trace: list[TraceEvent] = []

        self._msg_handlers: list[MessageHandler | None] = [None] * num_nodes
        self._timer_handlers: list[TimerHandler | None] = [None] * num_nodes

        self._h_lo = h_lo
        self._h_span = h_hi - h_lo
        self._b_lo = b_lo
        self._b_span = b_hi - b_lo

        # Per-receiver fast subset of honest senders for adversarial_async skew.
        self._fast_span = 0.2 * self._h_span
        self._slow_lo = h_lo + 0.55 * self._h_span
        self._slow_span = h_hi - self._slow_lo
        self._fast_honest_for_rx: list[frozenset[int]] = []

        honest_ids = [nid for nid in range(num_nodes) if nid not in byz_set]
        f_count = len(byz_set)
        if scheduler_mode == "adversarial_async" and honest_ids:
            if f_count > 0 and num_nodes > 2 * f_count:
                fast_count = min(len(honest_ids), max(1, num_nodes - 2 * f_count))
            else:
                fast_count = max(1, len(honest_ids) // 2)
            perm = honest_ids[:]
            self._rng.shuffle(perm)
            m_honest = len(perm)
            for rx in range(num_nodes):
                offset = rx % m_honest
                fast_subset = frozenset(
                    perm[(offset + k) % m_honest] for k in range(fast_count)
                )
                self._fast_honest_for_rx.append(fast_subset)
        else:
            for _rx in range(num_nodes):
                self._fast_honest_for_rx.append(frozenset())

    def register_handler(
        self,
        node_id: int,
        on_message: MessageHandler,
        on_timer: TimerHandler | None = None,
    ) -> None:
        """Register message and optional timer callbacks for ``node_id``."""
        if not (0 <= node_id < self.num_nodes):
            raise ValueError(f"node_id {node_id} out of range [0, {self.num_nodes}).")
        self._msg_handlers[node_id] = on_message
        self._timer_handlers[node_id] = on_timer

    def _sample_delay(self, sender: int, receiver: int) -> float:
        r = self._rng.random()
        if self.scheduler_mode == "random_async":
            return self._h_lo + self._h_span * r

        if sender in self.byzantine_ids:
            return self._b_lo + self._b_span * r

        if sender in self._fast_honest_for_rx[receiver]:
            return self._h_lo + self._fast_span * r

        return self._slow_lo + self._slow_span * r

    def send(self, sender: int, receiver: int, msg: Any) -> float:
        """Schedule delivery of ``msg`` from ``sender`` to ``receiver``."""
        if not (0 <= sender < self.num_nodes) or not (0 <= receiver < self.num_nodes):
            raise ValueError(f"Invalid endpoint pair ({sender}, {receiver}).")

        deliver_time = self.now + self._sample_delay(sender, receiver)
        seq = self._seq
        self._seq = seq + 1
        self.messages_sent += 1
        heapq.heappush(self._queue, (deliver_time, seq, 0, receiver, sender, msg))
        return deliver_time

    def broadcast(
        self,
        sender: int,
        msg: Any,
        targets: Sequence[int] | Iterable[int] | None = None,
    ) -> None:
        """Send the same ``msg`` to all nodes (or ``targets``)."""
        dests = range(self.num_nodes) if targets is None else targets
        for receiver in dests:
            self.send(sender, receiver, msg)

    def send_equivocating(self, sender: int, msg_by_receiver: Mapping[int, Any]) -> None:
        """Send distinct (equivocating) payloads from ``sender`` to selected receivers."""
        for receiver, payload in msg_by_receiver.items():
            self.send(sender, receiver, payload)

    def schedule_timer(self, node_id: int, delay: float, payload: Any) -> float:
        """Schedule a local timer callback for ``node_id`` after ``delay >= 0``."""
        if not (0 <= node_id < self.num_nodes):
            raise ValueError(f"node_id {node_id} out of range [0, {self.num_nodes}).")
        if delay < 0.0:
            raise ValueError(f"Timer delay must be >= 0, got {delay}.")

        fire_time = self.now + float(delay)
        seq = self._seq
        self._seq = seq + 1
        heapq.heappush(self._queue, (fire_time, seq, 1, node_id, -1, payload))
        return fire_time

    @property
    def pending_events(self) -> int:
        return len(self._queue)

    def step(self) -> bool:
        """Pop and process the next earliest event; return False if queue is empty."""
        if not self._queue:
            return False

        deliver_time, _seq, is_timer, receiver, sender, payload = heapq.heappop(self._queue)
        self.now = deliver_time

        if is_timer:
            self.timers_fired += 1
            if self.record_trace:
                self.trace.append(TraceEvent(deliver_time, "timer", -1, receiver, payload))
            th = self._timer_handlers[receiver]
            if th is not None:
                th(payload)
        else:
            self.messages_delivered += 1
            if self.record_trace:
                self.trace.append(TraceEvent(deliver_time, "msg", sender, receiver, payload))
            mh = self._msg_handlers[receiver]
            if mh is not None:
                mh(sender, payload)

        return True

    def run(
        self,
        stop_when: Callable[[], bool] | None = None,
        max_events: int | None = None,
    ) -> int:
        """Run discrete-event loop until queue empty, ``stop_when()`` is True, or ``max_events``."""
        processed = 0
        queue = self._queue
        heappop = heapq.heappop
        msg_handlers = self._msg_handlers
        timer_handlers = self._timer_handlers
        record_trace = self.record_trace
        trace = self.trace

        while queue:
            if stop_when is not None and stop_when():
                break
            if max_events is not None and processed >= max_events:
                raise RuntimeError(
                    f"AsyncNetwork exceeded max_events={max_events} without satisfying stop_when."
                )

            deliver_time, _seq, is_timer, receiver, sender, payload = heappop(queue)
            self.now = deliver_time
            processed += 1

            if is_timer:
                self.timers_fired += 1
                if record_trace:
                    trace.append(TraceEvent(deliver_time, "timer", -1, receiver, payload))
                th = timer_handlers[receiver]
                if th is not None:
                    th(payload)
            else:
                self.messages_delivered += 1
                if record_trace:
                    trace.append(TraceEvent(deliver_time, "msg", sender, receiver, payload))
                mh = msg_handlers[receiver]
                if mh is not None:
                    mh(sender, payload)

        return processed
