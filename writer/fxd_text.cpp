// fxd_text. See fxd_text.hpp.

#include "fxd_text.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>

namespace door
{
namespace fxd_text
{
const char *const kName = R"((%[-a-zA-Z$._0-9]+|%"[^"]*"))";
const char *const kOperand = R"((%[-a-zA-Z$._0-9]+|%"[^"]*"|@[-a-zA-Z$._0-9]+|[-+a-zA-Z0-9$._]+))";
const char *const kPair = R"((%[-a-zA-Z$._0-9]+|%"[^"]*"|zeroinitializer|undef|)"
                          R"(\{ (?:i32|half) [-+a-zA-Z0-9$._]+, (?:i32|half) [-+a-zA-Z0-9$._]+ \}))";
const char *const kAttachments = R"(((?:, ![-a-zA-Z$._0-9]+ ![0-9]+)*))";

std::vector<std::string> split_lines(const std::string &text)
{
    std::vector<std::string> lines;
    std::string line;
    for (const char c : text)
    {
        if (c == '\n')
        {
            lines.push_back(line);
            line.clear();
        }
        else if (c != '\r')
        {
            line += c;
        }
    }
    if (!line.empty())
        lines.push_back(line);
    return lines;
}

std::string joined_lines(const std::vector<std::string> &lines)
{
    std::string text;
    for (const std::string &line : lines)
    {
        text += line;
        text += '\n';
    }
    return text;
}

bool starts_with(const std::string &s, const char *prefix)
{
    return s.compare(0, std::strlen(prefix), prefix) == 0;
}

bool is_digit(char c)
{
    return c >= '0' && c <= '9';
}

bool is_name_char(char c)
{
    return std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '$' || c == '.' || c == '_';
}

bool names_value(const std::string &line, const std::string &name)
{
    size_t at = 0;
    while ((at = line.find(name, at)) != std::string::npos)
    {
        const size_t after = at + name.size();
        if (after >= line.size() || !is_name_char(line[after]))
            return true;
        at = after;
    }
    return false;
}

std::string renamed(const std::string &line, const std::string &name, const std::string &with)
{
    std::string out;
    size_t from = 0;
    size_t at = 0;
    while ((at = line.find(name, from)) != std::string::npos)
    {
        const size_t after = at + name.size();
        out += line.substr(from, at - from);
        out += (after < line.size() && is_name_char(line[after])) ? name : with;
        from = after;
    }
    return out + line.substr(from);
}

std::string made_by(const std::string &line)
{
    const size_t first = line.find_first_not_of(' ');
    if (first == std::string::npos || line[first] != '%')
        return std::string();
    const size_t equals = line.find(" = ", first);
    return equals == std::string::npos ? std::string() : line.substr(first, equals - first);
}

std::map<std::string, size_t> made_at_lines(const std::vector<std::string> &body)
{
    std::map<std::string, size_t> made_at;
    for (size_t i = 0; i < body.size(); ++i)
    {
        const std::string made = made_by(body[i]);
        if (!made.empty())
            made_at[made] = i;
    }
    return made_at;
}

std::string temporary_base(const std::string &result, const std::string &module_text, unsigned &counter)
{
    const std::string base = result[1] != '"' ? "%fxd." + result.substr(1) : "%fxd.q" + std::to_string(counter);
    std::string t = base;
    while (module_text.find(t + ".") != std::string::npos)
        t = base + ".c" + std::to_string(counter++);
    counter++;
    return t;
}

const std::regex &insert_pattern()
{
    static const std::regex pattern(std::string(R"(^\s*)") + kName +
                                    R"( = insertvalue \{ (i32|half), (i32|half) \} )" + kPair + R"(, (i32|half) )" +
                                    kOperand + R"(, ([01])\s*(;.*)?$)");
    return pattern;
}

const std::regex &extract_pattern()
{
    static const std::regex pattern(std::string(R"(^\s*)") + kName +
                                    R"( = extractvalue \{ (i32|half), (i32|half) \} )" + kName +
                                    R"(, ([01])\s*(;.*)?$)");
    return pattern;
}

bool constant_elements(const std::string &pair, const std::string &type, std::string elements[2])
{
    if (pair == "undef")
    {
        elements[0] = elements[1] = "undef";
        return true;
    }
    if (pair == "zeroinitializer")
    {
        elements[0] = elements[1] = type == "half" ? "0xH0000" : "0";
        return true;
    }
    static const std::regex constant(R"(^\{ (i32|half) ([-+a-zA-Z0-9$._]+), (i32|half) ([-+a-zA-Z0-9$._]+) \}$)");
    std::smatch match;
    if (!std::regex_match(pair, match, constant) || match[1].str() != type || match[3].str() != type)
        return false;
    elements[0] = match[2].str();
    elements[1] = match[4].str();
    return true;
}

bool type_and_value(const std::string &operand, std::string &type, std::string &value)
{
    size_t end = 0;
    if (!operand.empty() && operand[0] == '{')
    {
        int depth = 0;
        for (; end < operand.size(); ++end)
        {
            if (operand[end] == '{')
                depth++;
            if (operand[end] == '}' && --depth == 0)
            {
                ++end;
                break;
            }
        }
        if (depth != 0)
            return false;
    }
    else
    {
        end = operand.find(' ');
        if (end == std::string::npos)
            return false;
    }
    if (end >= operand.size() || operand[end] != ' ')
        return false;
    type = operand.substr(0, end);
    value = operand.substr(end + 1);
    return !value.empty();
}

bool parse_call(const std::string &line, Call &call)
{
    const size_t first = line.find_first_not_of(' ');
    if (first == std::string::npos)
        return false;
    call.indent = line.substr(0, first);
    size_t at = first;
    call.result.clear();
    if (line[first] == '%')
    {
        const size_t equals = line.find(" = ", first);
        if (equals == std::string::npos)
            return false;
        call.result = line.substr(first, equals - first);
        at = equals + 3;
    }
    if (line.compare(at, 5, "tail ") == 0)
        at += 5;
    else if (line.compare(at, 7, "notail ") == 0)
        at += 7;
    if (line.compare(at, 5, "call ") != 0)
        return false;
    at += 5;
    const size_t callee = line.find(" @", at);
    if (callee == std::string::npos)
        return false;
    call.type = line.substr(at, callee - at);
    const size_t open = line.find('(', callee);
    if (open == std::string::npos)
        return false;
    call.name = line.substr(callee + 2, open - callee - 2);
    call.operands.clear();
    int depth = 0;
    size_t start = open + 1;
    size_t close = std::string::npos;
    for (size_t i = open; i < line.size() && close == std::string::npos; ++i)
    {
        const char c = line[i];
        if (c == '(' || c == '{' || c == '<' || c == '[')
            depth++;
        else if ((c == ')' || c == '}' || c == '>' || c == ']') && --depth == 0)
            close = i;
        if ((c == ',' && depth == 1) || close == i)
        {
            std::string piece = line.substr(start, i - start);
            const size_t a = piece.find_first_not_of(' ');
            const size_t b = piece.find_last_not_of(' ');
            piece = a == std::string::npos ? std::string() : piece.substr(a, b - a + 1);
            if (!piece.empty())
            {
                std::pair<std::string, std::string> operand;
                if (!type_and_value(piece, operand.first, operand.second))
                    return false;
                call.operands.push_back(operand);
            }
            start = i + 1;
        }
    }
    if (close == std::string::npos)
        return false;
    static const std::regex rest(std::string(R"(^(?: #[0-9]+)?)") + kAttachments + R"(\s*(;.*)?$)");
    std::smatch match;
    const std::string after = line.substr(close + 1);
    if (!std::regex_match(after, match, rest))
        return false;
    call.attachments = match[1].str();
    return true;
}

bool integer_of(const std::string &value, long long &number)
{
    const size_t digits = !value.empty() && value[0] == '-' ? 1 : 0;
    if (digits >= value.size() || value.size() > 19)
        return false;
    for (size_t k = digits; k < value.size(); ++k)
    {
        if (!is_digit(value[k]))
            return false;
    }
    number = std::stoll(value);
    return true;
}

bool read_pair(const std::vector<std::string> &body, const std::map<std::string, size_t> &made_at,
               const std::string &pair, const std::string &type, const std::string &indent, const std::string &base,
               PairRead &read)
{
    if (pair.empty())
        return false;
    if (pair[0] != '%')
        return constant_elements(pair, type, read.elements);
    // Made by insertvalue: followed back to where both elements are known.
    bool have[2] = {false, false};
    std::string current = pair;
    for (int depth = 0; depth < 8; ++depth)
    {
        const auto made = made_at.find(current);
        std::smatch link;
        if (made == made_at.end() || !std::regex_match(body[made->second], link, insert_pattern()) ||
            link[2].str() != type || link[3].str() != type || link[5].str() != type)
            break;
        const int index = link[7].str() == "1" ? 1 : 0;
        if (!have[index])
        {
            read.elements[index] = link[6].str();
            have[index] = true;
        }
        read.made_by_lines.push_back(made->second);
        const std::string from = link[4].str();
        if (have[0] && have[1])
            return true;
        if (from[0] == '%')
        {
            current = from;
            continue;
        }
        std::string rest[2];
        if (!constant_elements(from, type, rest))
            break;
        for (int k = 0; k < 2; ++k)
        {
            if (!have[k])
                read.elements[k] = rest[k];
        }
        return true;
    }
    // Made elsewhere: read with extractvalue.
    read.made_by_lines.clear();
    read.extracted = true;
    for (int k = 0; k < 2; ++k)
    {
        read.elements[k] = base + "." + std::to_string(k);
        read.read_lines.push_back(indent + read.elements[k] + " = extractvalue { " + type + ", " + type + " } " + pair +
                                  ", " + std::to_string(k));
    }
    return true;
}

unsigned remove_unused_makers(std::vector<std::vector<std::string>> &out, const std::vector<std::string> &body,
                              const std::set<size_t> &makers)
{
    unsigned removed = 0;
    for (bool changed = true; changed;)
    {
        changed = false;
        for (const size_t maker : makers)
        {
            if (out[maker].empty())
                continue;
            const std::string made = made_by(body[maker]);
            bool used = false;
            for (size_t i = 0; i < out.size() && !used; ++i)
            {
                if (i == maker)
                    continue;
                for (const std::string &line : out[i])
                    used = used || names_value(line, made);
            }
            if (!used)
            {
                out[maker].clear();
                removed++;
                changed = true;
            }
        }
    }
    return removed;
}

namespace
{
// The numbers of a body's unnamed blocks and values in their order, the entry block's 0 included when it has no
// name; false when a line has a form not followed here.
bool numbers_in(const std::vector<std::string> &lines, std::vector<unsigned long> &numbers)
{
    numbers.clear();
    bool first = true;
    for (const std::string &line : lines)
    {
        const size_t start = line.find_first_not_of(' ');
        if (start == std::string::npos)
            continue;
        const size_t colon = line.find(':');
        const bool label = start == 0 && line[0] != ';' && colon != std::string::npos &&
                           (line.find(' ') == std::string::npos || colon < line.find(' '));
        if (first)
        {
            first = false;
            if (!label)
                numbers.push_back(0);
        }
        if (starts_with(line, "; <label>:"))
        {
            size_t end = 10;
            while (end < line.size() && is_digit(line[end]))
                ++end;
            if (end == 10)
                return false;
            numbers.push_back(std::stoul(line.substr(10, end - 10)));
            continue;
        }
        if (label)
        {
            if (is_digit(line[0]))
                return false; // a numbered label written out
            continue;
        }
        if (line[start] == '%' && start + 1 < line.size() && is_digit(line[start + 1]))
        {
            size_t end = start + 1;
            while (end < line.size() && is_digit(line[end]))
                ++end;
            if (line.compare(end, 3, " = ") == 0)
                numbers.push_back(std::stoul(line.substr(start + 1, end - start - 1)));
        }
    }
    return true;
}

// The line with its numbered values written with their new numbers; `ok` turns false for a number without one.
std::string renumbered(const std::string &line, const std::map<unsigned long, unsigned long> &numbers, bool &ok)
{
    std::string out;
    size_t i = 0;
    while (i < line.size())
    {
        if (line[i] == '%' && i + 1 < line.size() && line[i + 1] == '"')
        {
            const size_t end = line.find('"', i + 2);
            const size_t stop = end == std::string::npos ? line.size() : end + 1;
            out += line.substr(i, stop - i);
            i = stop;
            continue;
        }
        if (line[i] == '%' && i + 1 < line.size() && is_digit(line[i + 1]))
        {
            size_t end = i + 1;
            while (end < line.size() && is_digit(line[end]))
                ++end;
            if (end < line.size() && is_name_char(line[end]))
            {
                out += line.substr(i, end - i);
                i = end;
                continue;
            }
            const auto found = numbers.find(std::stoul(line.substr(i + 1, end - i - 1)));
            if (found == numbers.end())
            {
                ok = false;
                return line;
            }
            out += "%" + std::to_string(found->second);
            i = end;
            continue;
        }
        out += line[i];
        ++i;
    }
    return out;
}
} // namespace

bool renumber(std::vector<std::string> &lines, const std::vector<std::string> &original)
{
    std::vector<unsigned long> before;
    std::vector<unsigned long> after;
    if (!numbers_in(original, before) || !numbers_in(lines, after))
        return false;
    for (size_t i = 0; i < before.size(); ++i)
    {
        if (before[i] != i)
            return false;
    }
    std::map<unsigned long, unsigned long> numbers;
    for (size_t i = 0; i < after.size(); ++i)
    {
        if (i > 0 && after[i] <= after[i - 1])
            return false;
        numbers[after[i]] = static_cast<unsigned long>(i);
    }
    for (std::string &line : lines)
    {
        std::string head;
        std::string rest = line;
        if (starts_with(line, "; <label>:"))
        {
            size_t end = 10;
            while (end < line.size() && is_digit(line[end]))
                ++end;
            const auto block = numbers.find(std::stoul(line.substr(10, end - 10)));
            if (block == numbers.end())
                return false;
            head = "; <label>:" + std::to_string(block->second);
            rest = line.substr(end);
        }
        bool ok = true;
        line = head + renumbered(rest, numbers, ok);
        if (!ok)
            return false;
    }
    return true;
}

std::vector<std::string> write_bodies(const std::vector<std::string> &lines,
                                      const std::function<bool(std::vector<std::string> &body)> &write)
{
    std::vector<std::string> out;
    for (size_t i = 0; i < lines.size(); ++i)
    {
        out.push_back(lines[i]);
        if (!starts_with(lines[i], "define ") || lines[i].back() != '{')
            continue;
        size_t end = i + 1;
        while (end < lines.size() && lines[end] != "}")
            ++end;
        std::vector<std::string> body(lines.begin() + static_cast<std::ptrdiff_t>(i + 1),
                                      lines.begin() + static_cast<std::ptrdiff_t>(end));
        const std::vector<std::string> original = body;
        if (!write(body))
            body = original;
        out.insert(out.end(), body.begin(), body.end());
        i = end - 1;
    }
    return out;
}

std::vector<std::string> list_operands(const std::string &line, size_t open, size_t &close)
{
    std::vector<std::string> operands;
    std::string current;
    int depth = 0;
    bool in_string = false;
    close = std::string::npos;
    for (size_t i = open + 2; i < line.size(); ++i)
    {
        const char c = line[i];
        if (in_string)
        {
            current += c;
            in_string = c != '"';
            continue;
        }
        if (c == '"')
        {
            in_string = true;
            current += c;
            continue;
        }
        if (c == '}' && depth == 0)
        {
            close = i;
            break;
        }
        if (c == '{' || c == '(' || c == '<' || c == '[')
            depth++;
        if (c == '}' || c == ')' || c == '>' || c == ']')
            depth--;
        if (c == ',' && depth == 0)
        {
            operands.push_back(current);
            current.clear();
            continue;
        }
        current += c;
    }
    if (!current.empty())
        operands.push_back(current);
    for (std::string &operand : operands)
    {
        const size_t first = operand.find_first_not_of(' ');
        const size_t last = operand.find_last_not_of(' ');
        operand = first == std::string::npos ? std::string() : operand.substr(first, last - first + 1);
    }
    return operands;
}

size_t metadata_line(const std::vector<std::string> &lines, const std::string &name)
{
    for (size_t i = 0; i < lines.size(); ++i)
    {
        if (lines[i].compare(0, name.size() + 3, name + " = ") == 0)
            return i;
    }
    return lines.size();
}

std::string joined(const std::vector<std::string> &operands)
{
    std::string text;
    for (size_t i = 0; i < operands.size(); ++i)
        text += (i ? ", " : "") + operands[i];
    return text;
}

bool shader_model_at_least(const std::vector<std::string> &lines, long long major, long long minor)
{
    const size_t named = metadata_line(lines, "!dx.shaderModel");
    if (named == lines.size())
        return false;
    size_t close = 0;
    const std::vector<std::string> nodes = list_operands(lines[named], lines[named].find("!{"), close);
    if (nodes.size() != 1)
        return false;
    const size_t at = metadata_line(lines, nodes[0]);
    if (at == lines.size())
        return false;
    const std::vector<std::string> model = list_operands(lines[at], lines[at].find("!{"), close);
    long long said_major = 0, said_minor = 0;
    return model.size() == 3 && starts_with(model[1], "i32 ") && starts_with(model[2], "i32 ") &&
           integer_of(model[1].substr(4), said_major) && integer_of(model[2].substr(4), said_minor) &&
           (said_major > major || (said_major == major && said_minor >= minor));
}

bool set_shader_flags(std::vector<std::string> &lines, uint64_t bits, uint64_t &added)
{
    const size_t named = metadata_line(lines, "!dx.entryPoints");
    if (named == lines.size())
        return false;
    size_t close = 0;
    const std::vector<std::string> entries = list_operands(lines[named], lines[named].find("!{"), close);
    if (entries.size() != 1)
        return false;
    const size_t entry_at = metadata_line(lines, entries[0]);
    if (entry_at == lines.size())
        return false;
    const std::string entry_line = lines[entry_at];
    const size_t entry_open = entry_line.find("!{");
    size_t entry_close = 0;
    std::vector<std::string> entry = list_operands(entry_line, entry_open, entry_close);
    if (entry.size() != 5 || entry_close == std::string::npos)
        return false;
    std::vector<std::string> properties;
    if (entry[4] != "null")
    {
        const size_t at = metadata_line(lines, entry[4]);
        if (at == lines.size())
            return false;
        properties = list_operands(lines[at], lines[at].find("!{"), close);
    }
    bool found = false;
    for (size_t k = 0; k + 1 < properties.size(); k += 2)
    {
        if (properties[k] != "i32 0")
            continue;
        if (!starts_with(properties[k + 1], "i64 "))
            return false;
        const unsigned long long flags = std::stoull(properties[k + 1].substr(4));
        if ((flags & bits) == bits)
            return true;
        added = bits & ~flags;
        properties[k + 1] = "i64 " + std::to_string(flags | bits);
        found = true;
    }
    if (!found)
    {
        added = bits;
        properties.insert(properties.begin(), {"i32 0", "i64 " + std::to_string(bits)});
    }
    unsigned long next = 0;
    for (const std::string &line : lines)
    {
        if (line.size() > 1 && line[0] == '!' && is_digit(line[1]))
            next = std::max(next, std::stoul(line.substr(1)) + 1);
    }
    lines.push_back("!" + std::to_string(next) + " = !{" + joined(properties) + "}");
    entry[4] = "!" + std::to_string(next);
    lines[entry_at] = entry_line.substr(0, entry_open) + "!{" + joined(entry) + "}" + entry_line.substr(entry_close + 1);
    return true;
}

bool replace_shader_flags(std::vector<std::string> &lines, uint64_t bits)
{
    const size_t named = metadata_line(lines, "!dx.entryPoints");
    if (named == lines.size())
        return false;
    size_t close = 0;
    const std::vector<std::string> entries = list_operands(lines[named], lines[named].find("!{"), close);
    if (entries.size() != 1)
        return false;
    const size_t entry_at = metadata_line(lines, entries[0]);
    if (entry_at == lines.size())
        return false;
    const std::string entry_line = lines[entry_at];
    const size_t entry_open = entry_line.find("!{");
    size_t entry_close = 0;
    std::vector<std::string> entry = list_operands(entry_line, entry_open, entry_close);
    if (entry.size() != 5 || entry_close == std::string::npos)
        return false;
    std::vector<std::string> properties;
    if (entry[4] != "null")
    {
        const size_t at = metadata_line(lines, entry[4]);
        if (at == lines.size())
            return false;
        properties = list_operands(lines[at], lines[at].find("!{"), close);
    }
    bool found = false;
    for (size_t k = 0; k + 1 < properties.size(); k += 2)
    {
        if (properties[k] != "i32 0")
            continue;
        if (!starts_with(properties[k + 1], "i64 "))
            return false;
        properties[k + 1] = "i64 " + std::to_string(bits);
        found = true;
    }
    if (!found)
        properties.insert(properties.begin(), {"i32 0", "i64 " + std::to_string(bits)});
    unsigned long next = 0;
    for (const std::string &line : lines)
    {
        if (line.size() > 1 && line[0] == '!' && is_digit(line[1]))
            next = std::max(next, std::stoul(line.substr(1)) + 1);
    }
    lines.push_back("!" + std::to_string(next) + " = !{" + joined(properties) + "}");
    entry[4] = "!" + std::to_string(next);
    lines[entry_at] = entry_line.substr(0, entry_open) + "!{" + joined(entry) + "}" + entry_line.substr(entry_close + 1);
    return true;
}

std::vector<std::string> settle_declarations(const std::vector<std::string> &lines,
                                             const std::vector<std::string> &names,
                                             const std::vector<std::string> &needed, unsigned &removed)
{
    std::vector<bool> keep(lines.size(), true);
    for (const std::string &name : names)
    {
        const std::string callee = "@" + name + "(";
        bool called = false;
        size_t declared = lines.size();
        for (size_t i = 0; i < lines.size(); ++i)
        {
            if (lines[i].find(callee) == std::string::npos)
                continue;
            if (starts_with(lines[i], "declare "))
                declared = i;
            else
                called = true;
        }
        if (called || declared == lines.size())
            continue;
        keep[declared] = false;
        if (declared > 0 && starts_with(lines[declared - 1], "; Function Attrs:"))
            keep[declared - 1] = false;
        removed++;
    }
    std::vector<std::string> declarations;
    for (const std::string &declaration : needed)
    {
        const size_t at = declaration.find(" @");
        const size_t open = at == std::string::npos ? std::string::npos : declaration.find('(', at);
        if (open == std::string::npos)
            continue;
        const std::string callee = declaration.substr(at + 1, open - at);
        bool declared = false;
        for (const std::string &line : lines)
            declared = declared || (starts_with(line, "declare ") && line.find(callee) != std::string::npos);
        for (const std::string &line : declarations)
            declared = declared || line.find(callee) != std::string::npos;
        if (!declared)
            declarations.push_back(declaration);
    }
    std::vector<std::string> kept;
    size_t last_declaration = std::string::npos;
    for (size_t i = 0; i < lines.size(); ++i)
    {
        if (!keep[i])
            continue;
        kept.push_back(lines[i]);
        if (starts_with(lines[i], "declare "))
            last_declaration = kept.size() - 1;
    }
    if (!declarations.empty())
    {
        std::vector<std::string> added;
        for (const std::string &declaration : declarations)
        {
            added.push_back("");
            added.push_back(declaration);
        }
        const size_t at = last_declaration == std::string::npos ? kept.size() : last_declaration + 1;
        kept.insert(kept.begin() + static_cast<std::ptrdiff_t>(at), added.begin(), added.end());
    }
    return kept;
}

std::vector<std::string> with_type(const std::vector<std::string> &lines, const std::string &definition)
{
    const size_t equals = definition.find(" = type ");
    if (equals == std::string::npos)
        return lines;
    const std::string name = definition.substr(0, equals + 8);
    size_t last_type = std::string::npos;
    size_t first_function = lines.size();
    for (size_t i = 0; i < lines.size(); ++i)
    {
        if (starts_with(lines[i], name.c_str()))
            return lines;
        if (first_function == lines.size() && (starts_with(lines[i], "define ") || starts_with(lines[i], "declare ")))
            first_function = i;
        if (first_function == lines.size() && !lines[i].empty() && lines[i][0] == '%' &&
            lines[i].find(" = type ") != std::string::npos)
            last_type = i;
    }
    std::vector<std::string> out = lines;
    if (last_type != std::string::npos)
        out.insert(out.begin() + static_cast<std::ptrdiff_t>(last_type + 1), definition);
    else
        out.insert(out.begin() + static_cast<std::ptrdiff_t>(first_function), {definition, ""});
    return out;
}
} // namespace fxd_text
} // namespace door
