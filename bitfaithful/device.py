"""The one device helper. Every measurement gets its card from here; nothing else names a device.

    card = pick(road, card_name)      # refuses (raises Refusal) unless exactly one adapter matches
    x = card.put(x_cpu)               # move to the card and check it arrived there
    with card.step("matmul") as s:    # timed step with placement check
        y = a @ b
        s.out(y)
    card.off_card()                   # the steps that did not (fully) run on the card
"""
import contextlib
import re
import sys
import time
import warnings

import torch

_FALLBACK = re.compile(r"fall\s*back|not currently supported on the DML|run on the CPU", re.I)


def loaded_dll(name):
    """Path and file version of a library as this process really loaded it (Windows' own answer)."""
    import ctypes
    from ctypes import wintypes as W
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetModuleHandleW.restype = W.HMODULE
    h = k.GetModuleHandleW(name)
    if not h:
        return "not loaded"
    buf = ctypes.create_unicode_buffer(1024)
    k.GetModuleFileNameW(W.HMODULE(h), buf, 1024)
    path = buf.value
    v = ctypes.WinDLL("version")
    size = v.GetFileVersionInfoSizeW(path, None)
    ver = "?"
    if size:
        data = ctypes.create_string_buffer(size)
        v.GetFileVersionInfoW(path, 0, size, data)
        tr, n = ctypes.c_void_p(), ctypes.c_uint()
        if v.VerQueryValueW(data, "\\VarFileInfo\\Translation", ctypes.byref(tr), ctypes.byref(n)) and n.value >= 4:
            lang, cp = ctypes.c_ushort.from_address(tr.value).value, ctypes.c_ushort.from_address(tr.value + 2).value
            p = ctypes.c_void_p()
            if v.VerQueryValueW(data, "\\StringFileInfo\\%04x%04x\\FileVersion" % (lang, cp), ctypes.byref(p), ctypes.byref(n)):
                ver = ctypes.wstring_at(p.value, n.value).rstrip("\0")
    return "%s (%s)" % (ver, path)


class Refusal(Exception):
    """The measurement will not run like this (wrong or missing card)."""


class Step:
    def __init__(self, name):
        self.name = name
        self.seconds = 0.0
        self.wrong_place = []   # outputs found on another device
        self.fallbacks = []     # backend warnings that say an operator ran on the CPU
        self.outputs = 0

    @property
    def on_card(self):
        return self.outputs > 0 and not self.wrong_place and not self.fallbacks

    def why(self):
        if self.outputs == 0:
            return "no output was checked"
        return "; ".join(self.wrong_place + self.fallbacks)


class Card:
    def __init__(self, road, device, name, index, seen):
        self.road, self.device, self.name, self.index, self.seen = road, device, name, index, seen
        self.steps = []

    def versions(self):
        v = [("torch", torch.__version__)]
        if self.road == "rocm":
            v.append(("hip", getattr(torch.version, "hip", None)))
        else:
            import torch_directml
            from importlib.metadata import version
            v.append(("torch-directml", version("torch-directml")))
            v.append(("DirectML", loaded_dll("DirectML.dll")))
        v.append(("python", sys.version.split()[0]))
        return v

    def describe(self, res):
        res.head("road", {"rocm": "A (ROCm)", "dml": "B (DirectML)"}[self.road])
        res.head("device", "%s  [%s, index %d of: %s]" % (self.name, self.device, self.index, " | ".join(self.seen)))
        res.head("versions", ", ".join("%s %s" % kv for kv in self.versions()))

    def is_here(self, t):
        return t.device == self.device

    def require(self, t, what="tensor"):
        if not self.is_here(t):
            raise Refusal("%s is on %s, not on the chosen card %s" % (what, t.device, self.device))
        return t

    def put(self, t):
        return self.require(t.to(self.device), "input moved to the card")

    def sync(self, t=None):
        """Wait until the card has finished."""
        if self.road == "rocm":
            torch.cuda.synchronize(self.index)
        elif t is not None:
            t.reshape(-1)[:1].cpu()  # DirectML has no explicit wait; reading a value back forces completion

    def finish(self, t):
        """Strongest wait: the card's own wait, then one value of t read back to the CPU.
        Road B reads the first value only: reading the LAST value of a second product fails there
        with Windows' 'parameter is incorrect' and leaves the device unusable (measured 2026-12-17)."""
        self.sync(t)
        if self.road == "rocm":
            t.reshape(-1)[-1:].cpu()

    def hard_stop(self, dtype):
        """A reason if holding this dtype on the card is known to end the whole process, else ''.
        Road B aborts ('Invalid or unsupported data type', exit code 0xC0000409) for bfloat16 and
        for the FP8 dtypes (measured 2026-12-17)."""
        name = str(dtype).split(".")[-1]
        if self.road == "dml" and (name == "bfloat16" or name.startswith("float8")):
            return "not tried: on Road B a %s tensor on the card ends the process (recorded failure)" % name
        return ""

    @contextlib.contextmanager
    def step(self, name):
        s = Step(name)
        outs = []

        def out(*tensors):
            outs.extend(tensors)
            return tensors[0] if len(tensors) == 1 else tensors
        s.out = out
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            t0 = time.perf_counter()
            yield s
            self.sync(outs[-1] if outs else None)
            s.seconds = time.perf_counter() - t0
        for t in outs:
            s.outputs += 1
            if not self.is_here(t):
                s.wrong_place.append("an output is on %s" % t.device)
        for w in caught:
            msg = str(w.message).splitlines()[0]
            if _FALLBACK.search(msg):
                s.fallbacks.append(msg.split(" This may")[0].split(" (Triggered")[0][:200])
            else:
                print("warning in step %s: %s" % (name, msg), file=sys.stderr)
        self.steps.append(s)

    def off_card(self):
        return [s for s in self.steps if not s.on_card]

    def report_placement(self, res):
        bad = self.off_card()
        for s in bad:
            res.mark("step '%s' did NOT run cleanly on the card: %s" % (s.name, s.why()))
        res.line("placement: %d of %d steps ran on the card" % (len(self.steps) - len(bad), len(self.steps)))


def pick(road, card_name):
    torch.set_warn_always(True)  # backend warnings (CPU fallbacks) must show every time, not once
    want = card_name.lower()
    if road == "rocm":
        if not torch.cuda.is_available():
            raise Refusal("Road A: this PyTorch reports no ROCm device")
        seen = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        make = lambda i: torch.device("cuda:%d" % i)
    elif road == "dml":
        try:
            import torch_directml
        except ImportError as e:
            raise Refusal("Road B: torch-directml is not installed in this environment (%s)" % e)
        seen = [torch_directml.device_name(i).strip(" \x00") for i in range(torch_directml.device_count())]
        make = torch_directml.device
    else:
        raise Refusal("unknown road %r" % road)
    hits = [i for i, n in enumerate(seen) if want in n.lower()]
    if len(hits) != 1:
        raise Refusal("looked for exactly one adapter named like %r on road %s and found %d; adapters seen: %s"
                      % (card_name, road, len(hits), " | ".join(seen) or "none"))
    i = hits[0]
    return Card(road, make(i), seen[i], i, seen)
