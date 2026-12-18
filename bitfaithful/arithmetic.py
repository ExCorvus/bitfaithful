"""The eleven arithmetic operations of ExCorvus's writer, as tensor operations.

Her arithmetic piece (writer\\xbox_arithmetic_fxd.hpp/.cpp in this repository)
writes eleven of AMD's instructions with DXIL's own operations. Here each one is written with the same steps, in the
same order, as tensor operations, so they run wherever the tensors are (Road A: ROCm, Road B: DirectML):

  min3_f32 / max3_f32   FMin (FMax) of FMin (FMax) of a and b, and c                           (V_MIN3_F32 / V_MAX3_F32)
  med3_f32              a NaN among the three -> FMin of the three; otherwise
                        FMax(FMin(a, b), FMin(FMax(a, b), c))                                   (V_MED3_F32)
  min3_u32 / max3_u32   the same with UMin (UMax)                                               (V_MIN3_U32 / V_MAX3_U32)
  med3_u32              UMax(UMin(a, b), UMin(UMax(a, b), c))                                   (V_MED3_U32)
  bfi                   (mask & a) | (~mask & b)                                                (V_BFI_B32)
  alignbyte             the low 32 bits of hi:lo shifted right by 8 * (shift & 3)              (V_ALIGNBYTE_B32)
  cndmask               the second value where the lane's bit of the 64-bit mask {low, high}
                        is set, the first where it is clear                                     (V_CNDMASK_B32)
  pk_min_f16 / pk_max_f16  FMin (FMax) of each half of a pair                                  (V_PK_MIN_F16 / V_PK_MAX_F16)

FMin and FMax are DXIL's: a NaN beside a number gives the number, -0 counts below +0. They are written here from
operations that run on the card on both roads (the DirectML connector sends torch.fmin / torch.fmax to the processor):
the NaN test and a choice, then minimum / maximum, and between two zeros the sign read from 1 / x. The 32-bit words are
int32 tensors holding the bits; the unsigned order is the signed order with the top bit flipped. The connector sends
every bit shift to the processor, so the shifts are written without one: a shift left by k is the multiplication by
2^k (whole numbers multiply with 32-bit wraparound, both operands on the card); a logical shift right by k splits the
word into its two 16-bit halves, clears the bits that fall off, and scales each half by a power of two as a decimal
number - every value on the way has at most 16 significant bits, so each step is exact. cndmask takes the
lane's number as an input, as her piece takes it from DXIL's WaveGetLaneIndex. A pair is a tensor whose last size is 2.
"""
import torch

TOP = -0x80000000          # the top bit of a 32-bit word, as an int32 value


def fmin(a, b):
    """DXIL's FMin: a NaN beside a number gives the number (b when both are NaN), -0 below +0."""
    m = torch.minimum(a, b)
    zeros = (a == 0) & (b == 0)
    m = torch.where(zeros, torch.where(torch.reciprocal(a) < 0, a, b), m)
    return torch.where(torch.isnan(a), b, torch.where(torch.isnan(b), a, m))


def fmax(a, b):
    """DXIL's FMax: a NaN beside a number gives the number (b when both are NaN), +0 above -0."""
    m = torch.maximum(a, b)
    zeros = (a == 0) & (b == 0)
    m = torch.where(zeros, torch.where(torch.reciprocal(a) < 0, b, a), m)
    return torch.where(torch.isnan(a), b, torch.where(torch.isnan(b), a, m))


def min3_f32(a, b, c):
    return fmin(fmin(a, b), c)


def max3_f32(a, b, c):
    return fmax(fmax(a, b), c)


def med3_f32(a, b, c):
    nan = torch.isnan(a) | torch.isnan(b) | torch.isnan(c)
    minab = fmin(a, b)
    min3 = fmin(minab, c)
    maxab = fmax(a, b)
    mid = fmin(maxab, c)
    med = fmax(minab, mid)
    return torch.where(nan, min3, med)


def umin(a, b):
    return torch.bitwise_xor(torch.minimum(torch.bitwise_xor(a, TOP), torch.bitwise_xor(b, TOP)), TOP)


def umax(a, b):
    return torch.bitwise_xor(torch.maximum(torch.bitwise_xor(a, TOP), torch.bitwise_xor(b, TOP)), TOP)


def min3_u32(a, b, c):
    return umin(umin(a, b), c)


def max3_u32(a, b, c):
    return umax(umax(a, b), c)


def med3_u32(a, b, c):
    lo = umin(a, b)
    hi = umax(a, b)
    mid = umin(hi, c)
    return umax(lo, mid)


def bfi(mask, a, b):
    inside = torch.bitwise_and(mask, a)
    out = torch.bitwise_and(torch.bitwise_not(mask), b)
    return torch.bitwise_or(inside, out)


def _pow2(k, one, factors):
    """one * factors[s] for every s in 1, 2, 4, 8, 16 whose bit is set in k (k in 0..31): 2^k as a whole number, or
    2^-k as a decimal number. Only multiplications of tensors and choices."""
    p = one
    for s in (1, 2, 4, 8, 16):
        p = torch.where(torch.bitwise_and(k, s) != 0, p * torch.full_like(one, factors(s)), p)
    return p


def _pow2_int(k):
    """2^k for k in 0..31 as an int32 word (2^31 = the top bit, by wraparound)."""
    return _pow2(k, torch.ones_like(k), lambda s: 1 << s)


def _scale_down(v, k):
    """v / 2^k for whole numbers v with at most 16 significant bits whose low k bits are clear: exact as decimals."""
    one = torch.ones_like(v, dtype=torch.float32)
    return (v.to(torch.float32) * _pow2(k, one, lambda s: 2.0 ** -s)).to(torch.int32)


def shl(x, k):
    """Shift left of int32 words by k in 0..31 (a tensor), keeping the low 32 bits: x * 2^k."""
    return x * _pow2_int(k)


def lshr(x, k):
    """Logical shift right of int32 words by k in 0..31 (a tensor)."""
    high = _scale_down(torch.bitwise_and(x, -0x10000), torch.full_like(k, 16))   # bits 16..31, as -32768..32767
    high = torch.bitwise_and(high, 0xFFFF)                                       # ... as 0..65535
    low = torch.bitwise_and(x, 0xFFFF)
    small = k <= 16
    # k up to 16: the high half moves down by k (a multiplication by 2^(16 - k)), the low half loses its low k bits.
    up = torch.where(small, 16 - k, torch.zeros_like(k))
    kl = torch.where(small, k, torch.zeros_like(k))
    low_kept = low - torch.bitwise_and(low, _pow2_int(kl) - 1)
    near = torch.bitwise_or(high * _pow2_int(up), _scale_down(low_kept, kl))
    # k above 16: only the high half is left, moved down by k - 16.
    kh = torch.where(small, torch.zeros_like(k), k - 16)
    high_kept = high - torch.bitwise_and(high, _pow2_int(kh) - 1)
    far = _scale_down(high_kept, kh)
    return torch.where(small, near, far)


def alignbyte(hi, lo, shift):
    n = torch.bitwise_and(shift, 3)
    bits = n * torch.full_like(n, 8)
    low = lshr(lo, bits)
    left = torch.bitwise_and(32 - bits, 31)
    high = shl(hi, left)
    join = torch.bitwise_or(low, high)
    return torch.where(n == 0, lo, join)


def cndmask(mask_low, mask_high, first, second, lane):
    word = torch.where(lane < 32, mask_low, mask_high)
    bit = torch.bitwise_and(lshr(word, torch.bitwise_and(lane, 31)), 1)
    return torch.where(bit != 0, second, first)


def pk_min_f16(a, b):
    return fmin(a, b)


def pk_max_f16(a, b):
    return fmax(a, b)
