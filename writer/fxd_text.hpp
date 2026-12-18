// fxd_text: the pieces of LLVM's text form that the door's writers of the program's "xbox." functions share
// (xbox_arithmetic_fxd, xbox_lane_fxd, xbox_memory_fxd, xbox_typed_fxd): lines and value names, the pairs the
// functions take, the numbering of a function's unnamed values, metadata lists, the shader model, the shader flags and
// the declarations.
//
// The text is the form Microsoft's disassembler prints and Microsoft's assembler reads.
//
// Written for whiwhi's door (ExCorvus, 2026-12-04).

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <vector>

namespace door
{
namespace fxd_text
{
// A value's name; an operand as LLVM's text writes it (a value, a global, or a constant without commas or
// parentheses); a pair operand (a value, or a constant pair); the metadata a call carries after it, such as HLSL's
// precise (", !dx.precise !12").
extern const char *const kName;
extern const char *const kOperand;
extern const char *const kPair;
extern const char *const kAttachments;

std::vector<std::string> split_lines(const std::string &text);
std::string joined_lines(const std::vector<std::string> &lines);
bool starts_with(const std::string &s, const char *prefix);
bool is_digit(char c);
bool is_name_char(char c);

// Whether `name` stands in the line as a whole value name.
bool names_value(const std::string &line, const std::string &name);
// The line with every whole value name `name` written as `with`.
std::string renamed(const std::string &line, const std::string &name, const std::string &with);
// The name of the value a line makes ("  %12 = ..." -> "%12"), or nothing.
std::string made_by(const std::string &line);
// Where each value of a body is made: its name -> its line.
std::map<std::string, size_t> made_at_lines(const std::vector<std::string> &body);
// The base of the temporary names for the lines written for `result` ("%12" -> "%fxd.12"), one the module does not
// use yet.
std::string temporary_base(const std::string &result, const std::string &module_text, unsigned &counter);

// "<result> = insertvalue { T, T } <pair>, T <element>, <index>" and "<result> = extractvalue { T, T } <pair>,
// <index>", T i32 or half.
const std::regex &insert_pattern();
const std::regex &extract_pattern();

// The two elements of a constant pair ("{ i32 5, i32 7 }", zeroinitializer, undef).
bool constant_elements(const std::string &pair, const std::string &type, std::string elements[2]);

// A call line, read: "[<result> = ][tail |notail ]call <type> @<name>(<operands>)[ #N][, !kind !N ...][ ; ...]".
// A call that gives nothing (void) has no result.
struct Call
{
    std::string indent;
    std::string result;
    std::string type;
    std::string name;
    std::vector<std::pair<std::string, std::string>> operands; // type, value
    std::string attachments;                                    // the metadata it carries (", !dx.precise !12")
};
bool parse_call(const std::string &line, Call &call);
// An operand "T V" as its type and value; a type in braces is kept whole.
bool type_and_value(const std::string &operand, std::string &type, std::string &value);
// A constant integer as LLVM's text writes it.
bool integer_of(const std::string &value, long long &number);

// How a pair operand is read.
struct PairRead
{
    std::string elements[2];
    std::vector<size_t> made_by_lines;   // the insertvalue lines it was read from
    std::vector<std::string> read_lines; // the extractvalue lines it is read with
    bool extracted = false;
};

// The elements of a pair operand of type { T, T }: a constant as it is written; a pair made by insertvalue from what
// it was made of; any other pair with extractvalue lines, named `base`.0 and `base`.1.
bool read_pair(const std::vector<std::string> &body, const std::map<std::string, size_t> &made_at,
               const std::string &pair, const std::string &type, const std::string &indent, const std::string &base,
               PairRead &read);

// Takes out the lines in `makers` (insertvalue lines that made pairs read element by element) once no other line of
// `out` names what they make; `out[i]` holds what line i of `body` became. Returns how many were taken out.
unsigned remove_unused_makers(std::vector<std::vector<std::string>> &out, const std::vector<std::string> &body,
                              const std::set<size_t> &makers);

// Numbers the unnamed blocks and values of a written body again, in their order, as LLVM's text needs them. False
// when the original body's numbering is not LLVM's own, or a removed value is still named.
bool renumber(std::vector<std::string> &lines, const std::vector<std::string> &original);

// Calls `write` with the body of every function the module defines ("define ... {" to "}"). A body `write` answers
// false for is kept as it was. Returns the module's lines with the bodies as written.
std::vector<std::string> write_bodies(const std::vector<std::string> &lines,
                                      const std::function<bool(std::vector<std::string> &body)> &write);

// The operands of the metadata list "!{" ... "}" at `open`, split at the commas of the list's own level.
std::vector<std::string> list_operands(const std::string &line, size_t open, size_t &close);
// The line that defines metadata `name` ("!12", "!dx.entryPoints"), or the end.
size_t metadata_line(const std::vector<std::string> &lines, const std::string &name);
std::string joined(const std::vector<std::string> &operands);

// Whether the module is said as shader model major.minor or later (DXIL's !dx.shaderModel).
bool shader_model_at_least(const std::vector<std::string> &lines, long long major, long long minor);

// DXIL's shader flags (the entry's property tag 0): the bits in `bits` set, in a properties node of the module's own.
// `added` holds the bits that were not set before. False when the entry has another shape.
constexpr uint64_t kWaveOpsFlag = 1ull << 19;
constexpr uint64_t kInt64OpsFlag = 1ull << 20;
constexpr uint64_t kHeapIndexingFlag = 1ull << 30; // resources taken from the view table by their place
bool set_shader_flags(std::vector<std::string> &lines, uint64_t bits, uint64_t &added);
// Sets the shader's flags (entry property tag 0) to exactly `bits`, dropping any it had that are not in `bits`: for the
// answer of Microsoft's validator, which names the flags it works out from the module ("Flags declared=..., actual=...").
bool replace_shader_flags(std::vector<std::string> &lines, uint64_t bits);

// The module's lines with the declarations of the functions `names` that no call is left of taken out, with the
// comment line above them ("; Function Attrs: ..."), and the declarations `needed` (whole "declare" lines) added
// after the last declaration where their function is not declared yet. `removed` counts the declarations taken out.
std::vector<std::string> settle_declarations(const std::vector<std::string> &lines,
                                             const std::vector<std::string> &names,
                                             const std::vector<std::string> &needed, unsigned &removed);

// The module's lines with the named type `definition` ("%dx.types.fouri32 = type { i32, i32, i32, i32 }") added
// after its other type definitions, when the module does not define it yet.
std::vector<std::string> with_type(const std::vector<std::string> &lines, const std::string &definition);
} // namespace fxd_text
} // namespace door
