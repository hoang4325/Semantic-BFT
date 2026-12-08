"""Standard asynchronous Bracha Reliable Broadcast (RB) implementation."""

from __future__ import annotations

import math
from typing import Any, Callable, Hashable, NamedTuple

from .network import AsyncNetwork

KIND_VAL = "VAL"
KIND_ECHO = "ECHO"
KIND_READY = "READY"


def echo_threshold(n: int, f: int) -> int:
    """Return Bracha ECHO -> READY threshold: ceil((n + f + 1) / 2)."""
    if n < 3 * f + 1 or f < 0:
        raise ValueError(f"Bracha RB requires f >= 0 and n >= 3f + 1; got n={n}, f={f}.")
    return math.ceil((n + f + 1) / 2)


def ready_amp_threshold(f: int) -> int:
    """Return Bracha READY -> READY amplification threshold: f + 1."""
    if f < 0:
        raise ValueError(f"f must be >= 0; got {f}.")
    return f + 1


def deliver_threshold(f: int) -> int:
    """Return Bracha READY -> RB_Deliver threshold: 2f + 1."""
    if f < 0:
        raise ValueError(f"f must be >= 0; got {f}.")
    return 2 * f + 1


class RBMessage(NamedTuple):
    """Control/payload message for Bracha Reliable Broadcast."""

    kind: str
    tag: Any
    broadcaster: int
    value: Any


class _RBInstance:
    """Per-(tag, broadcaster) state tracked by a BrachaRBNode."""

    __slots__ = (
        "sent_echo",
        "sent_ready",
        "delivered",
        "delivered_value",
        "echo_from",
        "ready_from",
        "echo_counts",
        "ready_counts",
    )

    def __init__(self) -> None:
        self.sent_echo: bool = False
        self.sent_ready: bool = False
        self.delivered: bool = False
        self.delivered_value: Any = None
        self.echo_from: set[int] = set()
        self.ready_from: set[int] = set()
        self.echo_counts: dict[Any, int] = {}
        self.ready_counts: dict[Any, int] = {}


DeliverCallback = Callable[[Any, int, Any], None]
ValueValidator = Callable[[Any], bool]


class BrachaRBNode:
    """Asynchronous Bracha Reliable Broadcast protocol engine for one node."""

    def __init__(
        self,
        node_id: int,
        n: int,
        f: int,
        network: AsyncNetwork,
        on_deliver: DeliverCallback,
        value_validator: ValueValidator | None = None,
    ) -> None:
        if f < 0 or n < 3 * f + 1:
            raise ValueError(f"Bracha RB requires f >= 0 and n >= 3f + 1; got n={n}, f={f}.")
        if not (0 <= node_id < n):
            raise ValueError(f"node_id {node_id} out of range [0, {n}).")

        self.node_id: int = node_id
        self.n: int = n
        self.f: int = f
        self.network: AsyncNetwork = network
        self.on_deliver: DeliverCallback = on_deliver
        self.value_validator: ValueValidator | None = value_validator

        self.echo_thresh: int = echo_threshold(n, f)
        self.ready_amp_thresh: int = ready_amp_threshold(f)
        self.deliver_thresh: int = deliver_threshold(f)

        self._instances: dict[tuple[Any, int], _RBInstance] = {}
        self.delivered_values: dict[tuple[Any, int], Any] = {}

    def rb_broadcast(self, tag: Hashable, value: Any) -> None:
        """Initiate Bracha RB for ``(tag, self.node_id)`` with payload ``value``."""
        msg = RBMessage(KIND_VAL, tag, self.node_id, value)
        self.network.broadcast(self.node_id, msg)

    def get_delivered(self, tag: Hashable, broadcaster: int) -> tuple[bool, Any]:
        """Return ``(is_delivered, value)`` for instance ``(tag, broadcaster)``."""
        key = (tag, broadcaster)
        if key in self.delivered_values:
            return True, self.delivered_values[key]
        return False, None

    def handle_message(self, sender: int, msg: RBMessage) -> None:
        """Process an incoming ``RBMessage`` from ``sender``."""
        if not (0 <= sender < self.n):
            return
        broadcaster = msg.broadcaster
        if not (0 <= broadcaster < self.n):
            return
        if self.value_validator is not None and not self.value_validator(msg.value):
            return

        key = (msg.tag, broadcaster)
        inst = self._instances.get(key)
        if inst is None:
            inst = _RBInstance()
            self._instances[key] = inst
        elif inst.delivered and inst.sent_ready and inst.sent_echo:
            return

        kind = msg.kind
        value = msg.value

        if kind == KIND_VAL:
            if sender != broadcaster:
                return
            if not inst.sent_echo:
                inst.sent_echo = True
                self.network.broadcast(
                    self.node_id, RBMessage(KIND_ECHO, msg.tag, broadcaster, value)
                )
            return

        if kind == KIND_ECHO:
            if sender in inst.echo_from:
                return
            inst.echo_from.add(sender)
            new_count = inst.echo_counts.get(value, 0) + 1
            inst.echo_counts[value] = new_count
            if not inst.sent_ready and new_count >= self.echo_thresh:
                inst.sent_ready = True
                self.network.broadcast(
                    self.node_id, RBMessage(KIND_READY, msg.tag, broadcaster, value)
                )
            return

        if kind == KIND_READY:
            if sender in inst.ready_from:
                return
            inst.ready_from.add(sender)
            new_count = inst.ready_counts.get(value, 0) + 1
            inst.ready_counts[value] = new_count

            if not inst.sent_ready and new_count >= self.ready_amp_thresh:
                inst.sent_ready = True
                self.network.broadcast(
                    self.node_id, RBMessage(KIND_READY, msg.tag, broadcaster, value)
                )

            if not inst.delivered and new_count >= self.deliver_thresh:
                inst.delivered = True
                inst.delivered_value = value
                self.delivered_values[key] = value
                self.on_deliver(msg.tag, broadcaster, value)
