"""A bounded RPC adapter for trusted, fallible Python model clients."""

import json
import math
import multiprocessing as mp
import time


def _call(pipe, fn, args):
    # No protocol object crosses this boundary. The child cannot send pickles.
    try:
        value = fn(*args)
        if type(value) not in (int, float, str) or (
            type(value) is str and len(value) > 256
        ):
            raise ValueError()
        data = json.dumps(value, allow_nan=False).encode()
        pipe.send_bytes(data if len(data) <= 1024 else b"null")
    except Exception:  # noqa: BLE001 - untrusted callback or worker startup failure
        pipe.send_bytes(b"null")
    finally:
        pipe.close()


class BoundedOracle:
    """One attempt per invocation. None selects the deterministic fallback in Node."""

    def __init__(self, fn, seconds):
        if (
            type(seconds) not in (float, int)
            or not 0 < seconds <= 300
            or not math.isfinite(seconds)
        ):
            raise ValueError("deadline")
        self.fn = fn
        self.seconds = seconds
        self.calls = self.timeouts = self.errors = 0

    def __call__(self, kind, i, peers, options):
        self.calls += 1
        ctx = mp.get_context("spawn")
        read, write = ctx.Pipe(duplex=False)
        limit = time.monotonic() + self.seconds
        with read, write:
            proc = ctx.Process(
                target=_call,
                args=(write, self.fn, (kind, i, dict(peers), tuple(options))),
                daemon=True,
            )
            try:
                proc.start()
                write.close()
                if read.poll(max(0, limit - time.monotonic())):
                    result = json.loads(read.recv_bytes(1024))
                    if time.monotonic() <= limit:
                        if result is None:
                            self.errors += 1
                        return result
                self.timeouts += 1
            except Exception:  # noqa: BLE001 - untrusted callback or worker startup failure
                self.errors += 1
            finally:
                if proc.pid is not None:
                    proc.join(0.02)
                    if proc.is_alive():
                        proc.kill()
                        proc.join(1)
                    if not proc.is_alive():
                        proc.close()
        return None
