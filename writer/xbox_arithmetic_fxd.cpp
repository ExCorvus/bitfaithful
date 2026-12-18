// xbox_arithmetic_fxd. See xbox_arithmetic_fxd.hpp.

#include "xbox_arithmetic_fxd.hpp"

#include "fxd_text.hpp"

#include <regex>
#include <set>
#include <utility>
#include <vector>

namespace door
{
namespace
{
using fxd_text::kAttachments;
using fxd_text::kName;
using fxd_text::kOperand;
using fxd_text::kPair;
using fxd_text::made_at_lines;
using fxd_text::names_value;
using fxd_text::PairRead;
using fxd_text::renamed;
using fxd_text::starts_with;

enum class Kind
{
    MinF,
    MaxF,
    MedF,
    MinU,
    MaxU,
    MedU,
    Bfi,
    AlignByte,
    CndMask,
    PkMin,
    PkMax
};

struct Form
{
    const char *name;
    unsigned op; // the number of the operation the program's shaders give the function
    Kind kind;
};

const Form kForms[] = {
    {"xbox.Min3_F32", 8, Kind::MinF},           {"xbox.Max3_F32", 9, Kind::MaxF},
    {"xbox.Med3_F32", 10, Kind::MedF},          {"xbox.Min3_U32", 14, Kind::MinU},
    {"xbox.Max3_U32", 15, Kind::MaxU},          {"xbox.Med3_U32", 16, Kind::MedU},
    {"xbox.BFI", 23, Kind::Bfi},                {"xbox.V_ALIGNBYTE_B32", 332, Kind::AlignByte},
    {"xbox.V_CNDMASK_B32", 170, Kind::CndMask}, {"xbox.V_PK_MIN_F16", 223, Kind::PkMin},
    {"xbox.V_PK_MAX_F16", 224, Kind::PkMax},
};

const Form *form_named(const std::string &name)
{
    for (const Form &form : kForms)
    {
        if (name == form.name)
            return &form;
    }
    return nullptr;
}

// DXIL's operations used here, with DXIL's numbers, as Microsoft's compiler writes them.
constexpr unsigned kFMax = 35;
constexpr unsigned kFMin = 36;
constexpr unsigned kUMax = 39;
constexpr unsigned kUMin = 40;

// "<result> = call <float|i32> @xbox.<name>(i32 <op>, <type> a, <type> b, <type> c)", with what may follow.
const std::regex &three_pattern()
{
    static const std::regex pattern(std::string(R"(^(\s*))") + kName +
                                    R"( = (?:tail |notail )?call (float|i32) @(xbox\.[A-Za-z0-9_]+)\(i32 ([0-9]+), )" +
                                    R"((float|i32) )" + kOperand + R"(, (float|i32) )" + kOperand +
                                    R"(, (float|i32) )" + kOperand + R"(\)(?: #[0-9]+)?)" + kAttachments +
                                    R"(\s*(;.*)?$)");
    return pattern;
}

// "<result> = call <i32|{ half, half }> @xbox.<name>(i32 <op>, <pair type> a, <pair type> b)".
const std::regex &pair_pattern()
{
    static const std::regex pattern(
        std::string(R"(^(\s*))") + kName +
        R"( = (?:tail |notail )?call (i32|\{ half, half \}) @(xbox\.[A-Za-z0-9_]+)\(i32 ([0-9]+), )" +
        R"((\{ i32, i32 \}|\{ half, half \}) )" + kPair + R"(, (\{ i32, i32 \}|\{ half, half \}) )" + kPair +
        R"(\)(?: #[0-9]+)?)" + kAttachments + R"(\s*(;.*)?$)");
    return pattern;
}

std::string binary(const std::string &type, unsigned op, const std::string &a, const std::string &b)
{
    const std::string overload = type == "float" ? "f32" : (type == "half" ? "f16" : "i32");
    return "call " + type + " @dx.op.binary." + overload + "(i32 " + std::to_string(op) + ", " + type + " " + a + ", " +
           type + " " + b + ")";
}

// What one function's writing gives, kept apart until the function holds together.
struct Written
{
    std::map<std::string, unsigned> written;
    std::map<std::string, unsigned> not_yet;
    std::set<std::string> words;
    unsigned pairs_read = 0;
    unsigned pairs_extracted = 0;
    unsigned pair_lines_removed = 0;
    std::set<std::string> ops; // DXIL's operations used: "binary.f32", "isSpecialFloat.f32", ...
};

// Writes the calls of one function body. True with the body written; false with the body to be kept as it was.
bool write_function(std::vector<std::string> &body, const std::string &module_text, unsigned &counter, Written &w)
{
    const std::map<std::string, size_t> made_at = made_at_lines(body);

    // The elements of a pair operand: a written V_PK result from its halves, any other as fxd_text reads it.
    std::map<std::string, std::pair<std::string, std::string>> halves; // a written V_PK result -> its halves
    const auto read_pair = [&](const std::string &pair, const std::string &type, const std::string &indent,
                               const std::string &base, PairRead &read) {
        const auto written_halves = halves.find(pair);
        if (written_halves != halves.end())
        {
            read.elements[0] = written_halves->second.first;
            read.elements[1] = written_halves->second.second;
            return true;
        }
        return fxd_text::read_pair(body, made_at, pair, type, indent, base, read);
    };

    std::vector<std::vector<std::string>> out(body.size());
    for (size_t i = 0; i < body.size(); ++i)
        out[i].push_back(body[i]);
    struct PackedResult
    {
        size_t line;
        std::string indent;
        std::string base;
    };
    std::map<std::string, PackedResult> packed; // a written V_PK result -> where it was made
    std::set<size_t> pair_makers;
    bool lane_index = false;

    for (size_t i = 0; i < body.size(); ++i)
    {
        const std::string &line = body[i];
        const size_t at = line.find("@xbox.");
        const size_t open = at == std::string::npos ? std::string::npos : line.find('(', at);
        if (open == std::string::npos || line.find("call ") == std::string::npos)
            continue;
        const std::string name = line.substr(at + 1, open - at - 1);
        const Form *form = form_named(name);
        if (!form)
            continue;
        const bool pairs = form->kind == Kind::CndMask || form->kind == Kind::PkMin || form->kind == Kind::PkMax;
        std::smatch call;
        if (!std::regex_match(line, call, pairs ? pair_pattern() : three_pattern()) || call[4].str() != name ||
            std::stoul(call[5].str()) != form->op)
        {
            w.not_yet[name]++;
            w.words.insert(name + ": a call in another form than (i32 " + std::to_string(form->op) +
                           ", the three values or the two pairs)");
            continue;
        }
        const std::string indent = call[1].str();
        const std::string result = call[2].str();
        const std::string t = fxd_text::temporary_base(result, module_text, counter);
        std::vector<std::string> lines;
        // The metadata the call carries (HLSL's precise) goes onto every one of DXIL's operations written for it, as
        // Microsoft's compiler marks them.
        const std::string attachments = call[pairs ? 10 : 12].str();
        const auto put = [&](const std::string &value, const std::string &text) {
            lines.push_back(indent + value + " = " + text + (starts_with(text, "call ") ? attachments : ""));
        };

        if (!pairs)
        {
            const bool is_float = form->kind == Kind::MinF || form->kind == Kind::MaxF || form->kind == Kind::MedF;
            const std::string type = is_float ? "float" : "i32";
            if (call[3].str() != type || call[6].str() != type || call[8].str() != type || call[10].str() != type)
            {
                w.not_yet[name]++;
                w.words.insert(name + ": a call with other types");
                continue;
            }
            const std::string a = call[7].str();
            const std::string b = call[9].str();
            const std::string c = call[11].str();
            switch (form->kind)
            {
            case Kind::MinF:
            case Kind::MaxF:
            case Kind::MinU:
            case Kind::MaxU: {
                const bool is_min = form->kind == Kind::MinF || form->kind == Kind::MinU;
                const unsigned op = is_float ? (is_min ? kFMin : kFMax) : (is_min ? kUMin : kUMax);
                put(t + ".ab", binary(type, op, a, b));
                put(result, binary(type, op, t + ".ab", c));
                w.ops.insert(is_float ? "binary.f32" : "binary.i32");
                break;
            }
            case Kind::MedF: {
                // V_MED3_F32: with a NaN among the three, their minimum. Otherwise AMD's definition compares the
                // largest of the three bit for bit with a, then with b, and takes the larger of the other two: the
                // middle one in the order FMin and FMax keep (-0 below +0), which is what FMax of FMin(a, b) and
                // FMin(FMax(a, b), c) gives, with denormals treated as FMin and FMax treat them.
                put(t + ".na", "call i1 @dx.op.isSpecialFloat.f32(i32 8, float " + a + ")");
                put(t + ".nb", "call i1 @dx.op.isSpecialFloat.f32(i32 8, float " + b + ")");
                put(t + ".nc", "call i1 @dx.op.isSpecialFloat.f32(i32 8, float " + c + ")");
                put(t + ".nab", "or i1 " + t + ".na, " + t + ".nb");
                put(t + ".nan", "or i1 " + t + ".nab, " + t + ".nc");
                put(t + ".minab", binary("float", kFMin, a, b));
                put(t + ".min3", binary("float", kFMin, t + ".minab", c));
                put(t + ".maxab", binary("float", kFMax, a, b));
                put(t + ".mid", binary("float", kFMin, t + ".maxab", c));
                put(t + ".med", binary("float", kFMax, t + ".minab", t + ".mid"));
                put(result, "select i1 " + t + ".nan, float " + t + ".min3, float " + t + ".med");
                w.ops.insert("binary.f32");
                w.ops.insert("isSpecialFloat.f32");
                break;
            }
            case Kind::MedU: {
                put(t + ".lo", binary("i32", kUMin, a, b));
                put(t + ".hi", binary("i32", kUMax, a, b));
                put(t + ".mid", binary("i32", kUMin, t + ".hi", c));
                put(result, binary("i32", kUMax, t + ".lo", t + ".mid"));
                w.ops.insert("binary.i32");
                break;
            }
            case Kind::Bfi: {
                // a is the mask.
                put(t + ".in", "and i32 " + a + ", " + b);
                put(t + ".not", "xor i32 " + a + ", -1");
                put(t + ".out", "and i32 " + t + ".not, " + c);
                put(result, "or i32 " + t + ".in, " + t + ".out");
                break;
            }
            case Kind::AlignByte: {
                // a is the high dword, b the low dword, the low two bits of c the shift in bytes.
                put(t + ".n", "and i32 " + c + ", 3");
                put(t + ".bits", "shl i32 " + t + ".n, 3");
                put(t + ".low", "lshr i32 " + b + ", " + t + ".bits");
                put(t + ".back", "sub i32 32, " + t + ".bits");
                put(t + ".left", "and i32 " + t + ".back, 31");
                put(t + ".high", "shl i32 " + a + ", " + t + ".left");
                put(t + ".join", "or i32 " + t + ".low, " + t + ".high");
                put(t + ".zero", "icmp eq i32 " + t + ".n, 0");
                put(result, "select i1 " + t + ".zero, i32 " + b + ", i32 " + t + ".join");
                break;
            }
            default:
                break;
            }
        }
        else
        {
            const bool cndmask = form->kind == Kind::CndMask;
            const std::string type = cndmask ? "i32" : "half";
            const std::string pair_type = "{ " + type + ", " + type + " }";
            PairRead first;
            PairRead second;
            if (call[3].str() != (cndmask ? "i32" : pair_type) || call[6].str() != pair_type ||
                call[8].str() != pair_type ||
                !read_pair(call[7].str(), type, indent, t + (cndmask ? ".m" : ".a"), first) ||
                !read_pair(call[9].str(), type, indent, t + (cndmask ? ".v" : ".b"), second))
            {
                w.not_yet[name]++;
                w.words.insert(name + ": a call with other types, or a constant pair in another form");
                continue;
            }
            for (const PairRead *read : {&first, &second})
            {
                lines.insert(lines.end(), read->read_lines.begin(), read->read_lines.end());
                pair_makers.insert(read->made_by_lines.begin(), read->made_by_lines.end());
                (read->extracted ? w.pairs_extracted : w.pairs_read)++;
            }
            if (cndmask)
            {
                // The lane's bit of the 64-bit mask {low, high}; the second value where it is set.
                put(t + ".lane", "call i32 @dx.op.waveGetLaneIndex(i32 111)");
                put(t + ".low", "icmp ult i32 " + t + ".lane, 32");
                put(t + ".word", "select i1 " + t + ".low, i32 " + first.elements[0] + ", i32 " + first.elements[1]);
                put(t + ".shift", "and i32 " + t + ".lane, 31");
                put(t + ".bits", "lshr i32 " + t + ".word, " + t + ".shift");
                put(t + ".bit", "and i32 " + t + ".bits, 1");
                put(t + ".set", "icmp ne i32 " + t + ".bit, 0");
                put(result,
                    "select i1 " + t + ".set, i32 " + second.elements[1] + ", i32 " + second.elements[0]);
                lane_index = true;
            }
            else
            {
                const unsigned op = form->kind == Kind::PkMin ? kFMin : kFMax;
                put(t + ".0", binary("half", op, first.elements[0], second.elements[0]));
                put(t + ".1", binary("half", op, first.elements[1], second.elements[1]));
                halves[result] = {t + ".0", t + ".1"};
                packed[result] = {i, indent, t};
                w.ops.insert("binary.f16");
            }
        }
        out[i] = lines;
        w.written[name]++;
    }
    if (lane_index)
        w.ops.insert("waveGetLaneIndex");

    // A written V_PK result: read with extractvalue, it is read from its halves; with any other use, it is made
    // again from them.
    std::map<std::string, std::string> renames;
    for (const auto &result : packed)
    {
        bool needed = false;
        for (size_t i = 0; i < out.size(); ++i)
        {
            if (i == result.second.line)
                continue;
            bool reads_it = false;
            bool names_it = false;
            for (const std::string &line : out[i])
                names_it = names_it || names_value(line, result.first);
            if (!names_it)
                continue;
            std::smatch read;
            if (out[i].size() == 1 && out[i][0] == body[i] &&
                std::regex_match(body[i], read, fxd_text::extract_pattern()) && read[4].str() == result.first &&
                read[2].str() == "half" && read[3].str() == "half")
            {
                renames[read[1].str()] = read[5].str() == "1" ? halves[result.first].second : halves[result.first].first;
                reads_it = true;
            }
            if (reads_it)
            {
                out[i].clear();
                w.pair_lines_removed++;
            }
            else
            {
                needed = true;
            }
        }
        if (needed)
        {
            const PackedResult &made = result.second;
            out[made.line].push_back(made.indent + made.base + ".p = insertvalue { half, half } undef, half " +
                                     halves[result.first].first + ", 0");
            out[made.line].push_back(made.indent + result.first + " = insertvalue { half, half } " + made.base +
                                     ".p, half " + halves[result.first].second + ", 1");
        }
    }
    for (std::vector<std::string> &replacement : out)
    {
        for (std::string &line : replacement)
        {
            for (const auto &rename : renames)
                line = renamed(line, rename.first, rename.second);
        }
    }

    // The insertvalue lines that made the pairs read here, once nothing uses them.
    w.pair_lines_removed += fxd_text::remove_unused_makers(out, body, pair_makers);

    std::vector<std::string> written;
    for (const std::vector<std::string> &replacement : out)
        written.insert(written.end(), replacement.begin(), replacement.end());
    if (!fxd_text::renumber(written, body))
        return false;
    body.swap(written);
    return true;
}
} // namespace

ArithmeticFxd xbox_arithmetic_fxd(std::string &module_text)
{
    ArithmeticFxd done;
    std::set<std::string> words;
    std::set<std::string> ops;
    unsigned counter = 0;

    // The functions, one by one.
    const std::vector<std::string> out =
        fxd_text::write_bodies(fxd_text::split_lines(module_text), [&](std::vector<std::string> &body) {
            Written w;
            if (write_function(body, module_text, counter, w))
            {
                for (const auto &n : w.written)
                    done.written[n.first] += n.second;
                for (const auto &n : w.not_yet)
                    done.not_yet[n.first] += n.second;
                words.insert(w.words.begin(), w.words.end());
                done.pairs_read += w.pairs_read;
                done.pairs_extracted += w.pairs_extracted;
                done.pair_lines_removed += w.pair_lines_removed;
                ops.insert(w.ops.begin(), w.ops.end());
                return true;
            }
            for (const auto &n : w.written)
                done.not_yet[n.first] += n.second;
            for (const auto &n : w.not_yet)
                done.not_yet[n.first] += n.second;
            words.insert("a function whose numbering is not followed here");
            return false;
        });

    // The declarations of the functions no call is left of go, with the comment above them; DXIL's operations used
    // are declared.
    std::vector<std::string> names;
    for (const Form &form : kForms)
        names.push_back(form.name);
    static const std::pair<const char *, const char *> kDeclarations[] = {
        {"binary.f32", "declare float @dx.op.binary.f32(i32, float, float) nounwind readnone"},
        {"binary.i32", "declare i32 @dx.op.binary.i32(i32, i32, i32) nounwind readnone"},
        {"binary.f16", "declare half @dx.op.binary.f16(i32, half, half) nounwind readnone"},
        {"isSpecialFloat.f32", "declare i1 @dx.op.isSpecialFloat.f32(i32, float) nounwind readnone"},
        {"waveGetLaneIndex", "declare i32 @dx.op.waveGetLaneIndex(i32) nounwind readonly"},
    };
    std::vector<std::string> needed;
    for (const auto &declaration : kDeclarations)
    {
        if (ops.count(declaration.first))
            needed.push_back(declaration.second);
    }
    std::vector<std::string> kept = fxd_text::settle_declarations(out, names, needed, done.declarations_removed);

    // The lane number is one of DXIL's wave operations: the shader's flags say so.
    uint64_t added = 0;
    if (ops.count("waveGetLaneIndex") && !fxd_text::set_shader_flags(kept, fxd_text::kWaveOpsFlag, added))
        words.insert("the wave operations flag: the entry in another shape");
    done.wave_flag_added = added != 0;

    for (const std::string &line : words)
        done.not_yet_words += line + "\n";
    module_text = fxd_text::joined_lines(kept);
    return done;
}
} // namespace door
