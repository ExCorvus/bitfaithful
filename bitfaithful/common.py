"""Shared start and end of every measurement: arguments, process record, result file, exit code, timing."""
import argparse
import ctypes
import os
import statistics
import sys
import time
import traceback

from .device import Refusal, pick
from .report import Result

_PRIO = {0x4000: "below_normal", 0x40: "idle", 0x20: "normal", 0x8000: "above_normal", 0x80: "high", 0x100: "realtime"}


def process_record():
    """This process's priority and processors as Windows gives them; refuses a run pinned to a single processor."""
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.GetPriorityClass.argtypes = [ctypes.c_void_p]
    k.GetPriorityClass.restype = ctypes.c_uint32
    k.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    h = k.GetCurrentProcess()
    prio = k.GetPriorityClass(h)
    a, s = ctypes.c_size_t(), ctypes.c_size_t()
    k.GetProcessAffinityMask(h, ctypes.byref(a), ctypes.byref(s))
    procs = [i for i in range(64) if a.value >> i & 1]
    if len(procs) < 2:
        raise Refusal("pinned to a single processor")
    return {"priority": _PRIO.get(prio, hex(prio)), "processors": procs}


def run(title, body, add_args=None):
    p = argparse.ArgumentParser(description=title)
    p.add_argument("--road", required=True, choices=["rocm", "dml"])
    p.add_argument("--out", required=True)
    p.add_argument("--card-name", default="RX 9070 XT")
    if add_args:
        add_args(p)
    args = p.parse_args()
    res = Result(args.out, title)
    code = 0
    try:
        h = process_record()
        import torch
        torch.set_num_threads(len(h["processors"]))
        res.head("process", "pid %d, priority %s, processors %d..%d (%d), as this process read them from Windows"
                 % (os.getpid(), h["priority"], h["processors"][0], h["processors"][-1], len(h["processors"])))
        code = body(args, res) or 0
    except Refusal as e:
        res.status = "REFUSED"
        res.line("REFUSED: %s" % e)
        print("REFUSED: %s" % e, file=sys.stderr)
        code = 3
    except Exception as e:
        traceback.print_exc()
        res.status = "FAILED"
        res.line("FAILED: %s: %s" % (type(e).__name__, str(e).splitlines()[0][:300] if str(e) else ""))
        code = 2
    res.write()
    sys.exit(code)


def open_card(args, res):
    card = pick(args.road, args.card_name)
    card.describe(res)
    return card


def timed(card, fn, reps=5):
    """Median seconds for one call. A call is only counted as finished once a value of its answer
    has been read back from the card; short calls are timed in batches of at least ~50 ms so the
    read-back does not weigh on them."""
    def batch(inner):
        t0 = time.perf_counter()
        for _ in range(inner):
            out = fn()
        card.finish(out)
        return (time.perf_counter() - t0) / inner, out
    batch(1)                                   # warm-up
    once, _ = batch(1)
    inner = max(1, min(200, int(0.05 / max(once, 1e-6))))
    ts = []
    for _ in range(reps):
        t, out = batch(inner)
        ts.append(t)
    return statistics.median(ts), out
