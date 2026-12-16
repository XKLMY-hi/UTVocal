"""One local editor worker talking UTF-8 JSON and mono float32 PCM over pipes.

Only startup arguments may reference files. All requests carry a monotonically
increasing positive integer id and a nonnegative revision echoed by the worker.
Responses may arrive out of order. A client must always read the indicated
payload size, even when discarding a stale revision.
"""
import argparse
import json
from queue import Queue
import sys
import threading
from time import perf_counter

from . import bridge
from .resident import Session, Cancelled, allowed, arguments


MAX_LINE = 2*1024*1024
LIMIT = 8
ID_MAX = 2**53-1


def keys(items):
    value = dict(items)
    if len(value) != len(items):
        raise ValueError("Duplicate fields")
    return value


def invalid(x):
    raise ValueError("Non-finite JSON number")


def read_line(source):
    raw = source.readline(MAX_LINE+1)
    if not raw:
        return None
    if len(raw) > MAX_LINE:
        while raw and not raw.endswith(b"\n"):
            raw = source.readline(MAX_LINE+1)
        raise ValueError("Message too long")
    doc = json.loads(raw.decode("utf8"), object_pairs_hook=keys, parse_constant=invalid)
    if not isinstance(doc, dict):
        raise ValueError("Expected a JSON object")
    return doc


class Pipe:
    def __init__(self, source, dest):
        self.source, self.dest = source, dest
        self.jobs = Queue()
        self.pending = {}
        self.gate, self.output = threading.Lock(), threading.Lock()
        self.last = 0
        self.failure = None

    def send(self, identifier, revision, ok, info, audio=None):
        data = memoryview(audio).cast("B") if audio is not None else b""
        header = dict(format=bridge.FORMAT, id=identifier, revision=revision, ok=ok,
                      bytes=len(data), **info)
        line = (json.dumps(header, allow_nan=False, separators=(",", ":"))+"\n").encode("utf8")
        with self.output:
            self.dest.write(line)
            if data:
                self.dest.write(data)
            self.dest.flush()

    def consume(self, session):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            i, rev, op, data, cancel = job
            tic = perf_counter()
            audio = None
            try:
                result, audio = session.dispatch(op, data, cancel)
                ok = True
            except Cancelled:
                ok, result = False, dict(error="cancelled")
            except (ValueError, KeyError, TypeError, OverflowError, IndexError) as exc:
                ok, result = False, dict(error="invalid", message=str(exc)[:300])
            except Exception as exc:
                print(type(exc).__name__, str(exc)[:500], file=sys.stderr, flush=True)
                ok, result = False, dict(error="engine")
            # Cancellation is accepted up to this commit point. The host still
            # checks its revision if an edit races a completed PCM transfer.
            with self.gate:
                del self.pending[i]
                if cancel.is_set():
                    ok, result, audio = False, dict(error="cancelled"), None
            self.send(i, rev, ok, dict(op=op, engine_ms=(perf_counter()-tic)*1000., **result), audio)

    def receive(self):
        """Ingest commands concurrently. Queue at most LIMIT expensive jobs."""
        while True:
            i = rev = 0
            try:
                msg = read_line(self.source)
                if msg is None:
                    return
                i = bridge.integer(msg.pop("id", None), self.last+1, ID_MAX)
                self.last = i
                rev = bridge.integer(msg.pop("revision", None), 0, ID_MAX)
                op = msg.pop("op", None)
                if op == "cancel":
                    allowed(msg, ["target"])
                    target = bridge.integer(msg["target"], 1, i-1)
                    with self.gate:
                        flag = self.pending.get(target)
                        if flag is not None:
                            flag.set()
                    self.send(i, rev, True, dict(op=op, accepted=flag is not None, target=target))
                    continue
                if op == "close":
                    allowed(msg, [])
                    self.send(i, rev, True, dict(op=op))
                    return
                if op not in ("preview", "render"):
                    raise ValueError("Unknown operation")
                with self.gate:
                    if len(self.pending) < LIMIT:
                        cancel = self.pending[i] = threading.Event()
                        self.jobs.put((i, rev, op, msg, cancel))
                        continue
                self.send(i, rev, False, dict(error="busy"))
            except (ValueError, RecursionError, TypeError, OverflowError) as exc:
                self.send(i, rev, False, dict(error="invalid", message=str(exc)[:300]))

    def run(self, factory):
        # CUDA setup, warming, and all inference stay on the same thread.
        ready = threading.Event()

        def serve():
            try:
                instance = factory()
                status = instance.warm()
                self.send(0, 0, True, dict(op="ready", **status))
                ready.set()
                self.consume(instance)
            except Exception as exc:
                self.failure = exc
                ready.set()

        thread = threading.Thread(target=serve, name="utvocal-local")
        thread.start()
        try:
            ready.wait()
            if self.failure is None:
                self.receive()
        finally:
            self.jobs.put(None)
            thread.join()
        if self.failure is not None:
            raise self.failure


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    args = parser.parse_args(argv)
    import torch
    torch.set_num_threads(args.threads)
    try:
        Pipe(sys.stdin.buffer, sys.stdout.buffer).run(lambda:Session(args))
    except BrokenPipeError:
        return


if __name__ == "__main__":
    main()
