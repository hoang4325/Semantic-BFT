"""Post-authentication inbox for one strict projected ATSA receiver and one fresh session."""

import gzip
import json
import sys
from collections import Counter, deque
from pathlib import Path

from src import InitMessage, RBMessage, compute_phase2_rounds
from vnext.bench import generated, unpack
from vnext.core import Case, acceptable


class Inbox:
    """One slot per valid protocol action per authenticated peer. Never evict another peer."""

    def __init__(self, t, n, f):
        self.t, self.n, self.f = t, n, f
        self.rounds = compute_phase2_rounds(t)
        self.limit = 1 + self.rounds * (2 + 2 * n)
        self.ready = deque()
        self.peers = [deque() for _ in range(n)]
        self.used = [set() for _ in range(n)]
        self.rejected = Counter()
        self.high = 0
        self.pending = 0

    def offer(self, i, msg):
        # The authenticated transport supplies i, never a field chosen in msg.
        if not acceptable(self.t, self.n, self.f, self.rounds, i, msg):
            self.rejected["malformed"] += 1
            return False
        if type(msg) is InitMessage:
            key = ("I",)
        elif type(msg) is RBMessage:
            key = (msg.kind, msg.tag, msg.broadcaster)
        else:
            key = ("W", msg.round_idx)
        if key in self.used[i]:
            self.rejected["repeated_action"] += 1
            return False
        self.used[i].add(key)
        if len(self.used[i]) > self.limit:
            raise AssertionError("action alphabet exceeded")
        if not self.peers[i]:
            self.ready.append(i)
        self.peers[i].append(msg)
        self.pending += 1
        self.high = max(self.high, self.pending)
        return True

    def pop(self):
        i = self.ready.popleft()
        msg = self.peers[i].popleft()
        self.pending -= 1
        if self.peers[i]:
            self.ready.append(i)
        return i, msg


def replay(root):
    high = processed = trials = 0
    for line in (root / "tcp.jsonl").read_text().splitlines():
        row = json.loads(line)
        c = Case(**row["case"])
        if c.variant != "anchored" or not row["terminated"]:
            raise ValueError("requires completed anchored run")
        t, _, _ = generated(c)
        boxes = [Inbox(t, c.n, c.f) for _ in range(c.h)]
        for i, j, payload in json.loads(
            gzip.decompress((root / row["trace"]).read_bytes())
        ):
            if j >= c.h:
                continue
            if not boxes[j].offer(i, unpack(payload.encode())) and i < c.h:
                raise AssertionError("valid honest action rejected")
            processed += 1
        for box in boxes:
            high = max(high, box.high)
            while box.ready:
                box.pop()
        trials += 1
    return {
        "trials": trials,
        "deliveries_to_correct": processed,
        "max_buffered_actions_per_node": high,
    }


if __name__ == "__main__":
    print(json.dumps(replay(Path(sys.argv[1])), indent=2))
