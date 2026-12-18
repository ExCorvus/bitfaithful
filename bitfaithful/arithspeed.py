"""Speed of ExCorvus's arithmetic steps (bitfaithful\\arithmetic.py) against PyTorch's own way of the same maths, on the card.

For each piece of maths both ways run on the same inputs. A way that does not run on the card is timed anyway and
marked: its time is then the processor's (with the trips to and from it), and that row is no comparison of two card
ways. Times are the median of repeated calls, each batch counted finished only once a value of its answer has been
read back (common.timed). 'right' counts, for each way, the answers bit-identical with PyTorch's way computed on the
processor; the inputs hold no NaN and no very small (subnormal) numbers, so it speaks of ordinary numbers only (the
bit-for-bit judge of her steps against AMD's definitions is arithcheck). The bit insert has no row: PyTorch's own way of
it is the same three operations as hers. PyTorch has no middle-of-three; its way here is the median of the three, which
sorts - the clamp row is the fair comparison for med3.
"""
import torch

from . import arithmetic as ar
from .common import open_card, run, timed

SIZES = [1 << 20, 1 << 24]
LOW32 = 0xFFFFFFFF


def add_args(p):
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--quick", action="store_true", help="only the smaller size")


def _u64(w):
    """A 32-bit word as its unsigned value in 64 bits."""
    return torch.bitwise_and(w.to(torch.int64), LOW32)


def _i32(v):
    """The low 32 bits of a 64-bit value as an int32 word."""
    v = torch.bitwise_and(v, LOW32)
    return torch.where(v >= 1 << 31, v - (1 << 32), v).to(torch.int32)


def rows_for(c):
    """[(maths, PyTorch's way, her way)] on the inputs c, already on the card."""
    f, g, h, lo, hi = c["f"], c["g"], c["h"], c["lo"], c["hi"]
    w, v, u, k, s, lane = c["w"], c["v"], c["u"], c["k"], c["s"], c["lane"]
    return [
        ("smallest of two (fmin)", lambda: torch.fmin(f, g), lambda: ar.fmin(f, g)),
        ("largest of two (fmax)", lambda: torch.fmax(f, g), lambda: ar.fmax(f, g)),
        ("smallest of three (min3 f32)", lambda: torch.fmin(torch.fmin(f, g), h), lambda: ar.min3_f32(f, g, h)),
        ("largest of three (max3 f32)", lambda: torch.fmax(torch.fmax(f, g), h), lambda: ar.max3_f32(f, g, h)),
        ("middle of three (med3 f32)", lambda: torch.median(torch.stack([f, g, h]), dim=0).values,
         lambda: ar.med3_f32(f, g, h)),
        ("clamp to -0.5..0.5 (med3 f32)", lambda: torch.clamp(f, -0.5, 0.5), lambda: ar.med3_f32(f, lo, hi)),
        ("unsigned smallest of three (min3 u32)",
         lambda: _i32(torch.minimum(torch.minimum(_u64(w), _u64(v)), _u64(u))), lambda: ar.min3_u32(w, v, u)),
        ("unsigned middle of three (med3 u32)",
         lambda: _i32(torch.median(torch.stack([_u64(w), _u64(v), _u64(u)]), dim=0).values),
         lambda: ar.med3_u32(w, v, u)),
        ("shift left by a varying amount", lambda: torch.bitwise_left_shift(w, k), lambda: ar.shl(w, k)),
        ("logical shift right by a varying amount",
         lambda: _i32(torch.bitwise_right_shift(_u64(w), k.to(torch.int64))), lambda: ar.lshr(w, k)),
        ("byte align (alignbyte)",
         lambda: _i32(torch.bitwise_right_shift(torch.bitwise_or(torch.bitwise_left_shift(w.to(torch.int64), 32), _u64(v)),
                                                (torch.bitwise_and(s, 3) * 8).to(torch.int64))),
         lambda: ar.alignbyte(w, v, s)),
        ("lane choice by mask (cndmask)",
         lambda: torch.where(torch.bitwise_and(torch.bitwise_right_shift(torch.where(lane < 32, v, u),
                                                                         torch.bitwise_and(lane, 31)), 1) != 0, g, f),
         lambda: ar.cndmask(v, u, f, g, lane)),
        ("smallest of half pairs (pk_min f16)", lambda: torch.fmin(c["a16"], c["b16"]),
         lambda: ar.pk_min_f16(c["a16"], c["b16"])),
        ("largest of half pairs (pk_max f16)", lambda: torch.fmax(c["a16"], c["b16"]),
         lambda: ar.pk_max_f16(c["a16"], c["b16"])),
    ]


def inputs(n, seed):
    g = torch.Generator().manual_seed(seed)

    def floats():
        return torch.randn(n, generator=g, dtype=torch.float32) * 4.0

    def words():
        return torch.randint(-(1 << 31), 1 << 31, (n,), generator=g, dtype=torch.int64).to(torch.int32)

    return {"f": floats(), "g": floats(), "h": floats(),
            "lo": torch.full((n,), -0.5), "hi": torch.full((n,), 0.5),
            "w": words(), "v": words(), "u": words(),
            "k": torch.randint(0, 32, (n,), generator=g, dtype=torch.int32),
            "s": words(),
            "lane": torch.randint(0, 64, (n,), generator=g, dtype=torch.int32),
            "a16": torch.randn(n // 2, 2, generator=g, dtype=torch.float32).to(torch.float16),
            "b16": torch.randn(n // 2, 2, generator=g, dtype=torch.float32).to(torch.float16)}


def _bits(t):
    t = t.cpu()
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    if t.dtype == torch.float16:
        return t.view(torch.int16)
    return t


def _unchanged(res, who, on_card, cpu):
    """Marks every input that a way changed on the card (reading inputs must never change them)."""
    for key, t in on_card.items():
        if not torch.equal(_bits(t), _bits(cpu[key])):
            res.mark("%s changed its input '%s' on the card" % (who, key))


def _right(want, got):
    """How many answers are bit-identical with the processor's (0 if the answer has the wrong shape)."""
    got = _bits(got)
    if tuple(got.shape) != tuple(want.shape):
        return 0
    return int((got == want).sum())


def _way(card, label, fn):
    """Runs a way once as a step (where it ran), then times it. Returns (seconds, on_card, answer, why)."""
    with card.step(label) as st:
        first = st.out(fn())
    step = card.steps[-1]
    first = first.cpu()           # the answer judged is read back before any timing call runs
    seconds, _ = timed(card, fn)
    return seconds, step.on_card, first, ("" if step.on_card else step.why())


def body(args, res):
    card = open_card(args, res)
    sizes = SIZES[:1] if args.quick else SIZES
    res.head("inputs", "sizes %s numbers per input, seed %d; floats = normal * 4, words = every 32-bit pattern"
             % (", ".join(str(n) for n in sizes), args.seed))
    table = []
    for n in sizes:
        cpu = inputs(n, args.seed)
        res.line("%d numbers:" % n)
        for i, (maths, _t, _h) in enumerate(rows_for(cpu)):
            truth = rows_for(cpu)[i][1]
            # Each way gets its own copy of the inputs on the card, and the copy is checked afterwards: on Road B
            # torch.median's processor fallback writes into the memory of the tensors it was given (shown 2026-12-18).
            ct = {key: card.put(t) for key, t in cpu.items()}
            t_s, t_card, t_ans, t_why = _way(card, "%s, PyTorch, %d" % (maths, n), rows_for(ct)[i][1])
            _unchanged(res, "%s at %d: PyTorch's way" % (maths, n), ct, cpu)
            ch = {key: card.put(t) for key, t in cpu.items()}
            h_s, h_card, h_ans, h_why = _way(card, "%s, her steps, %d" % (maths, n), rows_for(ch)[i][2])
            _unchanged(res, "%s at %d: her steps" % (maths, n), ch, cpu)
            del ct, ch
            want = _bits(truth())
            count = h_ans.numel()
            t_right = _right(want, t_ans)
            h_right = _right(want, h_ans)
            if h_right != count:
                res.mark("%s at %d: her steps gave %d of %d answers bit-identical with the processor's"
                         % (maths, n, h_right, count))
            if t_right != count:
                res.mark("%s at %d: PyTorch's way on the card gave %d of %d answers bit-identical with the processor's"
                         % (maths, n, t_right, count))
            shape_ok = tuple(t_ans.shape) == tuple(h_ans.shape)
            same = t_right
            both = t_card and h_card and shape_ok
            ratio = h_s / t_s if both else float("nan")
            if not shape_ok:
                t_why = "PyTorch's way answered with shape %s instead of %s" % (tuple(t_ans.shape), tuple(h_ans.shape))
                verdict = t_why + " - a wrong answer, no comparison"
                res.mark("%s at %d: %s" % (maths, n, t_why))
            elif both:
                verdict = "her steps take %.2f times PyTorch's time" % ratio
            elif h_card:
                verdict = "PyTorch's way NOT on the card (%s); hers on the card - no comparison of two card ways" % t_why
            else:
                verdict = "her steps NOT on the card (%s)" % h_why
                res.mark("%s at %d: her steps did not run on the card: %s" % (maths, n, h_why))
            res.line("   %-40s PyTorch %.6f s, hers %.6f s; %s; right (as the processor): PyTorch %d, hers %d of %d"
                     % (maths, t_s, h_s, verdict, t_right, h_right, count))
            table.append([n, maths, t_s, t_card, h_s, h_card, ratio, t_right, h_right, count, t_why or h_why])
    res.csv("arithspeed.csv", ["numbers", "maths", "pytorch_seconds", "pytorch_on_card", "her_seconds", "her_on_card",
                               "her_time_over_pytorch_time", "pytorch_right", "her_right", "answers", "detail"], table)
    card.report_placement(res)


if __name__ == "__main__":
    run("Speed: her arithmetic steps against PyTorch's own way", body, add_args)
