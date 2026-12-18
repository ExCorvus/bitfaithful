"""Arithmetic check: the eleven operations of ExCorvus's arithmetic piece (bitfaithful\\arithmetic.py) computed on the card,
compared bit for bit with AMD's own definitions of the instructions, computed on the processor.

The reference does not reuse her steps. It follows the instructions' definitions directly:
  MIN3 / MAX3 F32       IEEE minNum / maxNum twice (a NaN beside a number gives the number), -0 below +0
  MED3 F32              a NaN among the three -> MIN3; otherwise the largest of the three, compared bit for bit with a,
                        then with b, and the larger of the other two taken (AMD's ISA text)
  MIN3 / MAX3 / MED3 U32  the smallest / largest / middle as unsigned 32-bit numbers
  BFI                   (mask & a) | (~mask & b)
  ALIGNBYTE             ((hi << 32) | lo) >> (8 * (shift & 3)), low 32 bits
  CNDMASK               bit 'lane' of the 64-bit mask (high << 32 | low) set -> second, else first
  PK_MIN / PK_MAX F16   minNum / maxNum of each half
Float inputs: every special value against every other (signed zeros, smallest and largest subnormal and normal,
infinities, quiet and signalling NaNs with payloads), then a seeded sample from every class. Integer inputs: the edge
words against each other, then a seeded sample. A NaN answer whose payload differs from the reference's is counted
apart from the bit-identical ones, never merged into them.
"""
import itertools

import numpy as np
import torch

from . import arithmetic as ar
from .common import open_card, run

F32_SPECIAL = [0x00000000, 0x00000001, 0x007FFFFF, 0x00800000, 0x3F800000, 0x3F800001, 0x7F7FFFFF,
               0x7F800000, 0x7FC00000, 0x7FC00123, 0x7FA00000, 0x7F800001]
F16_SPECIAL = [0x0000, 0x0001, 0x03FF, 0x0400, 0x3C00, 0x3C01, 0x7BFF, 0x7C00, 0x7E00, 0x7E12, 0x7D00, 0x7C01]
I32_SPECIAL = [0, 1, 2, 3, 0xFF, 0x7FFFFFFE, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFE, 0xFFFFFFFF, 0x01234567]


def add_args(p):
    p.add_argument("--n", type=int, default=300000, help="seeded sample size per operation")
    p.add_argument("--seed", type=int, default=23)


# ---- inputs ----------------------------------------------------------------------------------------------------------

def special_floats(words, width):
    sign = 0x80000000 if width == 32 else 0x8000
    return words + [w | sign for w in words]


def sample_floats(rng, n, width):
    mant, ebits = (23, 8) if width == 32 else (10, 5)
    emax = (1 << ebits) - 1
    per = n // 4
    m = rng.integers(0, 1 << mant, size=4 * per, dtype=np.int64)
    e = np.concatenate([np.zeros(per, np.int64), rng.integers(1, emax, per), np.full(per, emax, np.int64),
                        rng.integers(1, emax, per)])
    s = rng.integers(0, 2, size=4 * per, dtype=np.int64)
    w = (s << (width - 1)) | (e << mant) | m
    return w[rng.permutation(w.size)]


def triples(special, sample_a, sample_b, sample_c):
    """Every special against every other special, then the sample."""
    sp = np.array(list(itertools.product(special, repeat=3)), dtype=np.int64)
    return (np.concatenate([sp[:, 0], sample_a]), np.concatenate([sp[:, 1], sample_b]),
            np.concatenate([sp[:, 2], sample_c]))


def pairs(special, sample_a, sample_b):
    sp = np.array(list(itertools.product(special, repeat=2)), dtype=np.int64)
    return np.concatenate([sp[:, 0], sample_a]), np.concatenate([sp[:, 1], sample_b])


def as_i32(words):
    w = np.asarray(words, dtype=np.int64) & 0xFFFFFFFF
    return np.where(w >= 1 << 31, w - (1 << 32), w).astype(np.int32)


def as_i16(words):
    w = np.asarray(words, dtype=np.int64) & 0xFFFF
    return np.where(w >= 1 << 15, w - (1 << 16), w).astype(np.int16)


# ---- the reference, from AMD's definitions ---------------------------------------------------------------------------

def ref_min(x, y):
    xn, yn = np.isnan(x), np.isnan(y)
    with np.errstate(invalid="ignore"):
        take_x = (~xn & yn) | (~xn & ~yn & ((x < y) | ((x == y) & np.signbit(x))))
    return np.where(take_x, x, y)


def ref_max(x, y):
    xn, yn = np.isnan(x), np.isnan(y)
    with np.errstate(invalid="ignore"):
        take_x = (~xn & yn) | (~xn & ~yn & ((x > y) | ((x == y) & ~np.signbit(x))))
    return np.where(take_x, x, y)


def ref_med3_f32(a, b, c):
    nan = np.isnan(a) | np.isnan(b) | np.isnan(c)
    mx = ref_max(ref_max(a, b), c)
    mb = mx.view(np.int32)
    med = np.where(mb == a.view(np.int32), ref_max(b, c), np.where(mb == b.view(np.int32), ref_max(a, c), ref_max(a, b)))
    return np.where(nan, ref_min(ref_min(a, b), c), med)


def u(x):
    return x.astype(np.int64) & 0xFFFFFFFF


def ref_unsigned(a, b, c, which):
    s = np.sort(np.stack([u(a), u(b), u(c)]), axis=0)
    return as_i32(s[{"min": 0, "med": 1, "max": 2}[which]])


def ref_bfi(m, a, b):
    m, a, b = u(m), u(a), u(b)
    return as_i32((m & a) | (~m & 0xFFFFFFFF & b))


def ref_alignbyte(hi, lo, shift):
    joined = [((h << 32 | l) >> (8 * (s & 3))) & 0xFFFFFFFF
              for h, l, s in zip(u(hi).tolist(), u(lo).tolist(), u(shift).tolist())]
    return as_i32(joined)


def ref_cndmask(mlo, mhi, first, second, lane):
    mask = (u(mhi).astype(object) << 32) | u(mlo).astype(object)
    bit = np.array([(int(m) >> int(l)) & 1 for m, l in zip(mask.tolist(), lane.tolist())], dtype=bool)
    return np.where(bit, second, first)


# ---- comparing -------------------------------------------------------------------------------------------------------

def float_class(words, width):
    mant, ebits = (23, 8) if width == 32 else (10, 5)
    w = words.astype(np.int64)
    e = (w >> mant) & ((1 << ebits) - 1)
    m = w & ((1 << mant) - 1)
    emax = (1 << ebits) - 1
    return np.where(e == emax, np.where(m == 0, 3, 4), np.where(e == 0, np.where(m == 0, 0, 1), 2))


CLASS_NAMES = ["zero", "subnormal", "normal", "infinity", "NaN"]
RANK = np.array([1, 3, 0, 2, 4])          # which class of an input names a case: NaN, subnormal, infinity, zero, normal


def case_class(inputs, width):
    """A case is named by its most special input."""
    r = np.max(np.stack([RANK[float_class(x.view(np.int32 if width == 32 else np.int16), width)] for x in inputs]), axis=0)
    inv = np.argsort(RANK)
    return inv[r]


def any_tiny(inputs, width):
    """Per case, whether any input is a very small (subnormal) number."""
    return np.any(np.stack([float_class(x.view(np.int32 if width == 32 else np.int16), width) == 1 for x in inputs]), axis=0)


def compare(res, rows, op, got, want, classes, nan_aware, tiny=None):
    """tiny: per case, whether an input is a very small (subnormal) number; the wrong answers are split by it."""
    gb = got.view(np.int32 if got.dtype.itemsize == 4 else np.int16)
    wb = want.view(np.int32 if want.dtype.itemsize == 4 else np.int16)
    same = gb == wb
    nan_other = np.zeros_like(same)
    if nan_aware:
        nan_other = ~same & np.isnan(got) & np.isnan(want)
    names = CLASS_NAMES if classes is not None else ["all"]
    cls = classes if classes is not None else np.zeros(same.size, dtype=np.int64)
    parts = []
    for k, name in enumerate(names):
        sel = cls == k
        tot = int(sel.sum())
        if not tot:
            continue
        ok = int(same[sel].sum())
        nn = int(nan_other[sel].sum())
        parts.append("%s %d/%d%s" % (name, ok, tot, (" (+%d NaN, other payload)" % nn) if nn else ""))
        rows.append([op, name, ok, nn, tot])
    res.line("   %-11s bit-identical %d of %d   (%s)" % (op, int(same.sum()), same.size, ", ".join(parts)))
    wrong = ~same & ~nan_other
    if wrong.any():
        split = ""
        if tiny is not None:
            split = " (%d of them with a very small (subnormal) input, %d without one)" % (
                int((wrong & tiny).sum()), int((wrong & ~tiny).sum()))
        res.mark("%s: %d answers differ from AMD's definition%s" % (op, int(wrong.sum()), split))
        mask = 0xFFFFFFFF if gb.dtype == np.int32 else 0xFFFF
        for i in np.nonzero(wrong)[0][:3].tolist():
            res.line("      e.g. case %d: wanted 0x%x, got 0x%x" % (i, int(wb[i]) & mask, int(gb[i]) & mask))
    if nan_other.any():
        res.mark("%s: %d NaN answers carry another payload than the reference's" % (op, int(nan_other.sum())))
        mask = 0xFFFFFFFF if gb.dtype == np.int32 else 0xFFFF
        seen = {}
        for i in np.nonzero(nan_other)[0].tolist():
            key = (int(wb[i]) & mask, int(gb[i]) & mask)
            seen[key] = seen.get(key, 0) + 1
        for (w, g), k in sorted(seen.items(), key=lambda kv: -kv[1])[:6]:
            res.line("      NaN: wanted 0x%x, got 0x%x  (%d times)" % (w, g, k))


# ---- the run ---------------------------------------------------------------------------------------------------------

def body(args, res):
    card = open_card(args, res)
    rng = np.random.default_rng(args.seed)
    n = args.n
    rows = []

    def on_card(name, fn, *xs):
        with card.step(name) as st:
            got = st.out(fn(*[card.put(torch.from_numpy(np.ascontiguousarray(x))) for x in xs]))
        return got.cpu().numpy()

    # float32, three values
    fa, fb, fc = triples(special_floats(F32_SPECIAL, 32), *(sample_floats(rng, n, 32) for _ in range(3)))
    a, b, c = (as_i32(x).view(np.float32) for x in (fa, fb, fc))
    cls = case_class([a, b, c], 32)
    tiny = any_tiny([a, b, c], 32)
    res.line("float32 three values: %d cases (%d special triples)" % (a.size, len(special_floats(F32_SPECIAL, 32)) ** 3))
    for op, fn, ref in (("min3_f32", ar.min3_f32, lambda: ref_min(ref_min(a, b), c)),
                        ("max3_f32", ar.max3_f32, lambda: ref_max(ref_max(a, b), c)),
                        ("med3_f32", ar.med3_f32, lambda: ref_med3_f32(a, b, c))):
        compare(res, rows, op, on_card(op, fn, a, b, c), ref(), cls, True, tiny)

    # 32-bit words, three values
    ia, ib, ic = triples(I32_SPECIAL, *(rng.integers(0, 1 << 32, n, dtype=np.int64) for _ in range(3)))
    a, b, c = as_i32(ia), as_i32(ib), as_i32(ic)
    res.line("32-bit words, three values: %d cases" % a.size)
    for op, fn, ref in (("min3_u32", ar.min3_u32, lambda: ref_unsigned(a, b, c, "min")),
                        ("max3_u32", ar.max3_u32, lambda: ref_unsigned(a, b, c, "max")),
                        ("med3_u32", ar.med3_u32, lambda: ref_unsigned(a, b, c, "med")),
                        ("bfi", ar.bfi, lambda: ref_bfi(a, b, c))):
        compare(res, rows, op, on_card(op, fn, a, b, c), ref(), None, False)

    # alignbyte: every shift value 0..7 (only the low two bits count) for the edge words, then the sample
    sp = np.array(list(itertools.product(I32_SPECIAL, I32_SPECIAL, range(8))), dtype=np.int64)
    hi = as_i32(np.concatenate([sp[:, 0], rng.integers(0, 1 << 32, n, dtype=np.int64)]))
    lo = as_i32(np.concatenate([sp[:, 1], rng.integers(0, 1 << 32, n, dtype=np.int64)]))
    sh = as_i32(np.concatenate([sp[:, 2], rng.integers(0, 1 << 32, n, dtype=np.int64)]))
    res.line("alignbyte: %d cases" % hi.size)
    compare(res, rows, "alignbyte", on_card("alignbyte", ar.alignbyte, hi, lo, sh), ref_alignbyte(hi, lo, sh), None, False)

    # cndmask: every lane 0..63 against the edge masks, then the sample
    sp = np.array(list(itertools.product(I32_SPECIAL, I32_SPECIAL, range(64))), dtype=np.int64)
    m = sp.shape[0] + n
    mlo = as_i32(np.concatenate([sp[:, 0], rng.integers(0, 1 << 32, n, dtype=np.int64)]))
    mhi = as_i32(np.concatenate([sp[:, 1], rng.integers(0, 1 << 32, n, dtype=np.int64)]))
    lane = np.concatenate([sp[:, 2], rng.integers(0, 64, n, dtype=np.int64)]).astype(np.int32)
    first = as_i32(rng.integers(0, 1 << 32, m, dtype=np.int64))
    second = as_i32(rng.integers(0, 1 << 32, m, dtype=np.int64))
    res.line("cndmask: %d cases" % m)
    compare(res, rows, "cndmask", on_card("cndmask", ar.cndmask, mlo, mhi, first, second, lane),
            ref_cndmask(mlo, mhi, first, second, lane), None, False)

    # float16 pairs
    ha, hb = pairs(special_floats(F16_SPECIAL, 16), *(sample_floats(rng, 2 * n, 16) for _ in range(2)))
    a = as_i16(ha).view(np.float16)
    b = as_i16(hb).view(np.float16)
    if a.size % 2:
        a, b = a[:-1], b[:-1]
    cls = case_class([a, b], 16)
    tiny = any_tiny([a, b], 16)
    res.line("float16 pairs: %d halves" % a.size)
    for op, fn, ref in (("pk_min_f16", ar.pk_min_f16, ref_min), ("pk_max_f16", ar.pk_max_f16, ref_max)):
        got = on_card(op, fn, a.reshape(-1, 2), b.reshape(-1, 2)).reshape(-1)
        compare(res, rows, op, got, ref(a, b), cls, True, tiny)

    res.csv("arithcheck.csv", ["operation", "class", "bit_identical", "nan_other_payload", "total"], rows)
    card.report_placement(res)


if __name__ == "__main__":
    run("Arithmetic check (her eleven operations on the card against AMD's definitions)", body, add_args)
