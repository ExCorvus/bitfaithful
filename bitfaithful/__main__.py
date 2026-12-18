"""bitfaithful's command line.

    python -m bitfaithful roads                          which roads and cards this Python can reach
    python -m bitfaithful ops                            the eleven operations and what they take
    python -m bitfaithful run OP VALUES... --road R      one operation on your own numbers, judged bit for bit
    python -m bitfaithful ask QUESTION.json --road R     infer a one- or two-operation pipeline from bit examples
    python -m bitfaithful check --road R                 the whole judge (arithcheck) into a result folder
    python -m bitfaithful speed --road R                 the speed comparison (arithspeed) into a result folder

A road is reached through the Python that has its PyTorch: ROCm's for 'rocm', torch-directml's for 'dml'. 'run' and
'ask' also take '--road cpu' (the same steps on the processor).
"""
import argparse
import datetime
import json
import os
import sys

# Kinds of value: f32 / f16 = decimal numbers (or their bits as 0x...), u32 = 32-bit words, lane = 0..63.
OPS = {
    "min3_f32":   (("a", "f32"), ("b", "f32"), ("c", "f32")),
    "max3_f32":   (("a", "f32"), ("b", "f32"), ("c", "f32")),
    "med3_f32":   (("a", "f32"), ("b", "f32"), ("c", "f32")),
    "min3_u32":   (("a", "u32"), ("b", "u32"), ("c", "u32")),
    "max3_u32":   (("a", "u32"), ("b", "u32"), ("c", "u32")),
    "med3_u32":   (("a", "u32"), ("b", "u32"), ("c", "u32")),
    "bfi":        (("mask", "u32"), ("a", "u32"), ("b", "u32")),
    "alignbyte":  (("hi", "u32"), ("lo", "u32"), ("shift", "u32")),
    "cndmask":    (("mask_low", "u32"), ("mask_high", "u32"), ("first", "u32"), ("second", "u32"), ("lane", "lane")),
    "pk_min_f16": (("a", "f16"), ("b", "f16")),
    "pk_max_f16": (("a", "f16"), ("b", "f16")),
}

WHAT = {
    "min3_f32":   "smallest of three decimal numbers (V_MIN3_F32)",
    "max3_f32":   "largest of three decimal numbers (V_MAX3_F32)",
    "med3_f32":   "middle of three decimal numbers (V_MED3_F32)",
    "min3_u32":   "smallest of three unsigned words (V_MIN3_U32)",
    "max3_u32":   "largest of three unsigned words (V_MAX3_U32)",
    "med3_u32":   "middle of three unsigned words (V_MED3_U32)",
    "bfi":        "bit insert: (mask & a) | (~mask & b) (V_BFI_B32)",
    "alignbyte":  "low 32 bits of hi:lo shifted right by 8 * (shift & 3) (V_ALIGNBYTE_B32)",
    "cndmask":    "second where the lane's bit of the 64-bit mask is set, else first (V_CNDMASK_B32)",
    "pk_min_f16": "smallest of two half-precision numbers, each half of a pair alike (V_PK_MIN_F16)",
    "pk_max_f16": "largest of two half-precision numbers, each half of a pair alike (V_PK_MAX_F16)",
}


class Usage(Exception):
    pass


# ---- reading and writing values --------------------------------------------------------------------------------------

def parse_value(text, kind):
    import numpy as np
    t = text.strip().lower()
    if kind in ("f32", "f16"):
        width = 32 if kind == "f32" else 16
        if t.startswith("0x"):
            bits = int(t, 16)
            if bits >= 1 << width:
                raise Usage("%r does not fit in %d bits" % (text, width))
            if width == 32:
                return np.array([bits], dtype=np.uint32).view(np.float32)[0]
            return np.array([bits], dtype=np.uint16).view(np.float16)[0]
        try:
            v = float(t)
        except ValueError:
            raise Usage("%r is not a number (write e.g. 1.5, -0, inf, nan, 1e-40, or bits as 0x7fc00001)" % text)
        return np.float32(v) if width == 32 else np.float16(v)
    try:
        v = int(t, 0)
    except ValueError:
        raise Usage("%r is not a whole number (write e.g. 7, -1, 0xffffffff)" % text)
    if kind == "lane":
        if not 0 <= v <= 63:
            raise Usage("lane %d is outside 0..63" % v)
        return np.int32(v)
    if not -(1 << 31) <= v < 1 << 32:
        raise Usage("%r does not fit in 32 bits" % text)
    v &= 0xFFFFFFFF
    return np.int32(v - (1 << 32) if v >= 1 << 31 else v)


def parse_list(text, kind):
    import numpy as np
    vals = [parse_value(p, kind) for p in text.split(",") if p.strip() != ""]
    if not vals:
        raise Usage("an empty value list")
    dtype = {"f32": np.float32, "f16": np.float16}.get(kind, np.int32)
    return np.array(vals, dtype=dtype)


def show(v, kind):
    import numpy as np
    if kind == "f32":
        return "%-14s (0x%08x)" % ("%.9g" % float(v), int(np.array([v], np.float32).view(np.uint32)[0]))
    if kind == "f16":
        return "%-10s (0x%04x)" % ("%.5g" % float(v), int(np.array([v], np.float16).view(np.uint16)[0]))
    w = int(v) & 0xFFFFFFFF
    return "%-10d (0x%08x)" % (w, w)


def bits(v, kind):
    import numpy as np
    if kind == "f32":
        return int(np.array([v], np.float32).view(np.uint32)[0])
    if kind == "f16":
        return int(np.array([v], np.float16).view(np.uint16)[0])
    return int(v) & 0xFFFFFFFF


# ---- the commands ----------------------------------------------------------------------------------------------------

def cmd_ops(_args):
    for op, ins in OPS.items():
        print("%-11s %s" % (op, WHAT[op]))
        print("%-11s   takes: %s" % ("", ", ".join("%s (%s)" % (n, k) for n, k in ins)))
    print()
    print("kinds: f32 / f16 = decimal numbers: 1.5, -0, inf, -inf, nan, 1e-40, or their bits as 0x7fc00001;")
    print("       u32 = 32-bit words: 7, -1, 0xffffffff;  lane = 0..63.")
    print("Each value may be a comma list (1,2,3); a single value is used for every case.")
    return 0


def cmd_roads(_args):
    import torch
    print("python: %s" % sys.executable)
    print("torch: %s" % torch.__version__)
    hip = getattr(torch.version, "hip", None)
    if hip and torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print("road rocm: card %d: %s" % (i, torch.cuda.get_device_name(i).strip()))
    else:
        print("road rocm: not in this Python")
    try:
        import torch_directml
        for i in range(torch_directml.device_count()):
            print("road dml: card %d: %s" % (i, torch_directml.device_name(i).strip(" \x00")))
    except ImportError:
        print("road dml: not in this Python (torch-directml is not installed)")
    print("road cpu: always (for 'run' only)")
    return 0


def reference(op, xs):
    """AMD's definition, computed independently with numpy (the judge's own reference)."""
    from . import arithcheck as ac
    if op == "min3_f32":
        return ac.ref_min(ac.ref_min(xs[0], xs[1]), xs[2])
    if op == "max3_f32":
        return ac.ref_max(ac.ref_max(xs[0], xs[1]), xs[2])
    if op == "med3_f32":
        return ac.ref_med3_f32(*xs)
    if op in ("min3_u32", "max3_u32", "med3_u32"):
        return ac.ref_unsigned(xs[0], xs[1], xs[2], op[:3])
    if op == "bfi":
        return ac.ref_bfi(*xs)
    if op == "alignbyte":
        return ac.ref_alignbyte(*xs)
    if op == "cndmask":
        return ac.ref_cndmask(*xs)
    if op == "pk_min_f16":
        return ac.ref_min(*xs)
    return ac.ref_max(*xs)


def cmd_run(args):
    import numpy as np
    import torch
    from . import arithmetic as ar
    from .device import Refusal, pick
    if args.op not in OPS:
        raise Usage("no operation %r; see: python -m bitfaithful ops" % args.op)
    ins = OPS[args.op]
    if len(args.values) != len(ins):
        raise Usage("%s takes %d values (%s), got %d" % (args.op, len(ins), ", ".join(n for n, _ in ins), len(args.values)))
    lists = [parse_list(t, k) for t, (_, k) in zip(args.values, ins)]
    n = max(x.size for x in lists)
    for x, (name, _) in zip(lists, ins):
        if x.size not in (1, n):
            raise Usage("'%s' has %d values; every list must have %d values or one" % (name, x.size, n))
    xs = [np.broadcast_to(x, (n,)).copy() for x in lists]
    out_kind = {"f32": "f32", "f16": "f16"}.get(ins[0][1], "u32")
    if args.op == "cndmask":
        out_kind = "u32"
    fn = getattr(ar, args.op)

    if args.road == "cpu":
        got = fn(*[torch.from_numpy(x) for x in xs]).numpy()
        where = "the processor (road cpu)"
        on_card = None
    else:
        try:
            card = pick(args.road, args.card_name)
        except Refusal as e:
            if args.json:
                print(json.dumps({"status": "refused", "reason": str(e)}))
            else:
                print("REFUSED: %s" % e, file=sys.stderr)
            return 3
        with card.step(args.op) as st:
            got = st.out(fn(*[card.put(torch.from_numpy(x)) for x in xs]))
        got = got.cpu().numpy()
        on_card = card.steps[-1].on_card
        where = "%s (road %s)" % (card.name.strip(), args.road)
        if not on_card:
            where += " - did NOT run cleanly on the card: %s" % card.steps[-1].why()

    want = reference(args.op, xs)
    same = [bits(got[i], out_kind) == bits(want[i], out_kind) for i in range(n)]
    code = 2 if on_card is False else (0 if all(same) else 1)
    if args.json:
        def hexed(v, kind):
            return ("0x%04x" if kind == "f16" else "0x%08x") % bits(v, kind)
        result = {
            "status": "computed",
            "operation": args.op,
            "definition": WHAT[args.op],
            "road": args.road,
            "device": "the processor" if args.road == "cpu" else card.name.strip(),
            "placement_clean": on_card,
            "cases": [{
                "inputs": {name: hexed(x[i], kind) for x, (name, kind) in zip(xs, ins)},
                "answer": hexed(got[i], out_kind),
                "definition_answer": hexed(want[i], out_kind),
                "agrees_with_definition": bool(same[i]),
            } for i in range(n)],
            "agreeing_cases": int(sum(same)),
            "case_count": n,
        }
        if on_card is False:
            result["placement_reason"] = card.steps[-1].why()
        print(json.dumps(result))
        return code
    print("%s: %s" % (args.op, WHAT[args.op]))
    print("computed on: %s" % where)
    for i in range(n):
        print("case %d" % i)
        for x, (name, kind) in zip(xs, ins):
            print("   %-10s %s" % (name, show(x[i], kind)))
        print("   %-10s %s" % ("answer", show(got[i], out_kind)))
        if same[i]:
            print("   %-10s bit-identical with AMD's definition" % "judge")
        else:
            print("   %-10s DIFFERS: AMD's definition gives %s" % ("judge", show(want[i], out_kind)))
    print("%d of %d answers bit-identical with AMD's definition" % (sum(same), n))
    return code


def cmd_ask(args):
    from . import ask
    try:
        return ask.run_question(args.question, args.road, args.card_name, OPS, one_line=args.json)
    except ask.Usage as e:
        raise Usage(str(e))


def cmd_measure(args, which):
    from . import common
    out = args.out or os.path.join("results", "%s-%s-%s" % (which, args.road, datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")))
    argv = [which, "--road", args.road, "--out", out, "--card-name", args.card_name]
    if which == "arithcheck":
        from . import arithcheck as mod
        argv += ["--n", str(args.n), "--seed", str(args.seed)]
        title = "Arithmetic check (her eleven operations on the card against AMD's definitions)"
    else:
        from . import arithspeed as mod
        argv += ["--seed", str(args.seed)] + (["--quick"] if args.quick else [])
        title = "Speed: her arithmetic steps against PyTorch's own way"
    print("result folder: %s" % os.path.abspath(out))
    sys.argv = argv
    common.run(title, mod.body, mod.add_args)   # writes summary.txt and ends the process with its exit code


def main(argv=None):
    p = argparse.ArgumentParser(prog="bitfaithful", description="One meaning per operation, bit for bit, on every road.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ops", help="the eleven operations and what they take")
    sub.add_parser("roads", help="which roads and cards this Python can reach")
    r = sub.add_parser("run", help="one operation on your own numbers, judged bit for bit")
    r.add_argument("op")
    r.add_argument("values", nargs="+", help="one value or comma list per input; see 'ops'")
    r.add_argument("--road", required=True, choices=["rocm", "dml", "cpu"])
    r.add_argument("--card-name", default="RX 9070 XT")
    r.add_argument("--json", action="store_true", help="print one JSON line instead of the text report")
    a = sub.add_parser("ask", help="infer a one- or two-operation pipeline from bit examples")
    a.add_argument("question", help="JSON file with examples and unseen inputs; no operation name or expected answers")
    a.add_argument("--road", required=True, choices=["rocm", "dml", "cpu"])
    a.add_argument("--card-name", default="RX 9070 XT")
    a.add_argument("--json", action="store_true", help="print the JSON answer on one line")
    c = sub.add_parser("check", help="the whole judge into a result folder")
    c.add_argument("--road", required=True, choices=["rocm", "dml"])
    c.add_argument("--out")
    c.add_argument("--card-name", default="RX 9070 XT")
    c.add_argument("--n", type=int, default=300000, help="seeded sample size per operation")
    c.add_argument("--seed", type=int, default=23)
    s = sub.add_parser("speed", help="the speed comparison into a result folder")
    s.add_argument("--road", required=True, choices=["rocm", "dml"])
    s.add_argument("--out")
    s.add_argument("--card-name", default="RX 9070 XT")
    s.add_argument("--seed", type=int, default=11)
    s.add_argument("--quick", action="store_true", help="only the smaller size")
    args = p.parse_args(argv)
    try:
        if args.cmd == "ops":
            return cmd_ops(args)
        if args.cmd == "roads":
            return cmd_roads(args)
        if args.cmd == "run":
            return cmd_run(args)
        if args.cmd == "ask":
            return cmd_ask(args)
        return cmd_measure(args, "arithcheck" if args.cmd == "check" else "arithspeed")
    except Usage as e:
        print("bitfaithful: %s" % e, file=sys.stderr)
        return 64


if __name__ == "__main__":
    sys.exit(main())
