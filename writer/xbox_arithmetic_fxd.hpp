// xbox_arithmetic_fxd (function xbox door): the program's eleven arithmetic "xbox." functions written with DXIL's own
// operations.
//
// The program's shaders call functions of their own for some of AMD's instructions, named after them, with DXIL's
// place for the number of the operation first. Windows' DXIL says each with its own operations, the way AMD's public
// LLVM backend defines the instructions:
// - xbox.Min3_F32 / xbox.Max3_F32 (i32 8 / 9, float a, b, c): FMin (FMax) of FMin (FMax) of a and b, and c.
// - xbox.Med3_F32 (i32 10, float a, b, c): the middle one as V_MED3_F32 gives it. With a NaN among the three, the
//   minimum of the three. Otherwise AMD's definition (the largest compared bit for bit with a, then with b, and the
//   larger of the other two taken) gives the middle one in the order FMin and FMax keep, -0 below +0: FMax of
//   FMin(a, b) and FMin(FMax(a, b), c).
// - xbox.Min3_U32 / Max3_U32 / Med3_U32 (i32 14 / 15 / 16, i32 a, b, c): the same with UMin and UMax.
// - xbox.BFI (i32 23, i32 mask, a, b): (mask & a) | (~mask & b), as V_BFI_B32.
// - xbox.V_ALIGNBYTE_B32 (i32 332, i32 hi, lo, shift): the low 32 bits of hi:lo shifted right by 8 * (shift & 3).
// - xbox.V_CNDMASK_B32 (i32 170, {i32, i32} lane mask, {i32, i32} values): the second value where this lane's bit
//   of the 64-bit mask {low, high} is set, the first where it is clear; the lane's number from DXIL's
//   WaveGetLaneIndex, with DXIL's wave operations flag in the shader's flags.
// - xbox.V_PK_MIN_F16 / V_PK_MAX_F16 (i32 223 / 224, {half, half} a, b): FMin (FMax) of each half.
//
// The metadata a call carries, such as HLSL's precise mark (", !dx.precise !12"), goes onto every one of DXIL's
// operations written for it, as Microsoft's compiler marks them.
//
// The pairs are read element by element: a constant as it is written, a pair made by insertvalue from what it was
// made of, a written V_PK result from its two halves, any other pair with extractvalue. A V_PK result read with
// extractvalue is read from its halves. Lines that made or read pairs and are no longer used are taken out, and the
// unnamed values are numbered again, in their order.
//
// It works on a module in LLVM's text form, like llvm.copysign.fxd: the form Microsoft's disassembler prints and
// Microsoft's assembler reads. A function whose numbering it cannot follow is left as it was.
//
// Written for whiwhi's door (ExCorvus, 2026-12-04: "Yes, write them").

#pragma once

#include <map>
#include <string>

namespace door
{
struct ArithmeticFxd
{
    // Calls written with DXIL's own operations, by function name.
    std::map<std::string, unsigned> written;
    // Calls not written yet, by function name; they stay as they were.
    std::map<std::string, unsigned> not_yet;
    // Why they are not written yet, in words, one per line (DXIL's types and names only).
    std::string not_yet_words;
    // Declarations taken out, once no call of them is left.
    unsigned declarations_removed = 0;
    // Pair operands read element by element without extractvalue, and those read with extractvalue.
    unsigned pairs_read = 0;
    unsigned pairs_extracted = 0;
    // Lines that made or read pairs, taken out because nothing uses them any more.
    unsigned pair_lines_removed = 0;
    // Whether DXIL's wave operations flag was added to the shader's flags (for the lane number).
    bool wave_flag_added = false;
};

// Writes, in the module's text, every call of the eleven functions with DXIL's own operations.
ArithmeticFxd xbox_arithmetic_fxd(std::string &module_text);
} // namespace door
