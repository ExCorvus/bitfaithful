"""Independent bit-level check of the workbench's q03 question.

This program deliberately uses only Python's standard library. It does not import
bitfaithful, NumPy, or PyTorch, and it does not read expected/ or summary.json.
Its only question input is the raw JSON containing examples and unseen inputs.

FMin/FMax return an original input word, so NaN payloads and signed zeros are
never reconstructed by host floating-point arithmetic. Non-NaN comparisons use
Python floats only as an exact comparison aid: every binary32 value, including
a subnormal, is exactly representable as a Python binary64 value. NaN detection
and all returned bits come directly from the binary32 words.

The three-operation definitions follow the supplied writer's public instruction
definitions: Min3/Max3 are two FMin/FMax operations; Med3 uses its documented
NaN-to-Min3 case and FMax(FMin(a,b), FMin(FMax(a,b),c)) otherwise.
"""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

MASK32 = 0xFFFFFFFF
OP_NAMES = ("min3_f32", "max3_f32", "med3_f32")


def word(value):
    result = int(value, 0) if isinstance(value, str) else int(value)
    if not 0 <= result <= MASK32:
        raise ValueError("not a binary32 word: %r" % (value,))
    return result


def fmt(value):
    return "0x%08x" % value


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def is_nan(bits):
    return ((bits >> 23) & 0xFF) == 0xFF and (bits & 0x7FFFFF) != 0


def sign(bits):
    return (bits >> 31) & 1


def comparison_value(bits):
    """Exact numeric value for a non-NaN binary32 word."""
    return struct.unpack(">f", bits.to_bytes(4, "big"))[0]


def fmin(a, b):
    # A NaN beside a number gives the number; two NaNs give the second word.
    if is_nan(a):
        return b
    if is_nan(b):
        return a
    av = comparison_value(a)
    bv = comparison_value(b)
    if av < bv:
        return a
    if bv < av:
        return b
    if av == 0.0 and sign(a) != sign(b):
        return a if sign(a) else b       # -0 below +0
    return a


def fmax(a, b):
    # A NaN beside a number gives the number; two NaNs give the second word.
    if is_nan(a):
        return b
    if is_nan(b):
        return a
    av = comparison_value(a)
    bv = comparison_value(b)
    if av > bv:
        return a
    if bv > av:
        return b
    if av == 0.0 and sign(a) != sign(b):
        return b if sign(a) else a       # +0 above -0
    return a


def min3(a, b, c):
    return fmin(fmin(a, b), c)


def max3(a, b, c):
    return fmax(fmax(a, b), c)


def med3(a, b, c):
    if is_nan(a) or is_nan(b) or is_nan(c):
        return min3(a, b, c)
    min_ab = fmin(a, b)
    max_ab = fmax(a, b)
    middle = fmin(max_ab, c)
    return fmax(min_ab, middle)


OPS = {"min3_f32": min3, "max3_f32": max3, "med3_f32": med3}


def expression(pipeline):
    first, second, replace = pipeline
    inner = "%s(x0, x1, x2)" % first
    args = ["x0", "x1", "x2"]
    args[replace] = inner
    return "%s(%s)" % (second, ", ".join(args))


def evaluate(pipeline, inputs):
    first, second, replace = pipeline
    xs = [word(v) for v in inputs]
    middle = OPS[first](*xs)
    second_inputs = list(xs)
    second_inputs[replace] = middle
    output = OPS[second](*second_inputs)
    trace = {
        "inputs": [fmt(v) for v in xs],
        "first": first,
        "middle": fmt(middle),
        "previous_answer_replaces_input": replace,
        "second": second,
        "second_inputs": [fmt(v) for v in second_inputs],
        "output": fmt(output),
    }
    return output, trace


def self_tests():
    tests = [
        ("min subnormal order", min3(1, 2, 3), 1),
        ("max subnormal order", max3(1, 2, 3), 3),
        ("min signed zero", fmin(0x80000000, 0x00000000), 0x80000000),
        ("max signed zero", fmax(0x80000000, 0x00000000), 0x00000000),
        ("min NaN beside number", fmin(0x7FC00123, 0x3F800000), 0x3F800000),
        ("max NaN beside number", fmax(0x7FC00123, 0x3F800000), 0x3F800000),
        ("min two NaNs keeps second payload", fmin(0x7FC00123, 0x7FA00000), 0x7FA00000),
        ("max two NaNs keeps second payload", fmax(0x7FC00123, 0x7FA00000), 0x7FA00000),
        ("med NaN uses min3", med3(0x7FC00123, 0x40A00000, 0x40800000), 0x40800000),
    ]
    return [{"name": name, "actual": fmt(actual), "expected": fmt(expected), "passed": actual == expected}
            for name, actual, expected in tests]


def compare_road(path, independent):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    expected_by_expression = {entry["expression"]: entry["answers"] for entry in independent["fitting"]}
    reported_by_expression = {entry.get("expression"): entry.get("answers", [])
                              for entry in data.get("fitting", [])}
    differences = []
    for expr in sorted(set(expected_by_expression) | set(reported_by_expression)):
        if expr not in reported_by_expression:
            differences.append({"expression": expr, "issue": "missing fitting pipeline"})
            continue
        if expr not in expected_by_expression:
            differences.append({"expression": expr, "issue": "extra fitting pipeline"})
            continue
        expected = expected_by_expression[expr]
        actual = reported_by_expression[expr]
        for index in range(max(len(expected), len(actual))):
            want = expected[index] if index < len(expected) else None
            got = actual[index] if index < len(actual) else None
            if want != got:
                differences.append({"expression": expr, "index": index, "expected": want, "actual": got})
    return {
        "path": str(path),
        "sha256": sha256(path),
        "reported_status": data.get("status"),
        "reported_fitting_count": data.get("fitting_count"),
        "reported_unique_answer_sets": data.get("unique_answer_sets"),
        "reported_placement_clean": data.get("placement_clean"),
        "matches_independent": not differences,
        "differences": differences,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", required=True)
    parser.add_argument("--road-output", action="append", default=[],
                        metavar="ROAD=JSON", help="reported ask output to compare; repeatable")
    args = parser.parse_args()

    question_path = Path(args.question)
    question = json.loads(question_path.read_text(encoding="utf-8"))
    if question.get("kind") != "f32" or question.get("steps") != 2:
        raise ValueError("this verifier expects the two-step f32 q03 question")
    examples = question["examples"]
    questions = question["questions"]
    if any(len(case["inputs"]) != 3 for case in examples + questions):
        raise ValueError("this verifier expects three inputs per case")

    pipelines = [(first, second, replace)
                 for first in OP_NAMES
                 for second in OP_NAMES
                 for replace in range(3)]
    fitting = []
    for pipeline in pipelines:
        if all(evaluate(pipeline, case["inputs"])[0] == word(case["output"]) for case in examples):
            answers = [fmt(evaluate(pipeline, case["inputs"])[0]) for case in questions]
            fitting.append({"pipeline": pipeline, "expression": expression(pipeline), "answers": answers})

    answer_sets = {tuple(entry["answers"]) for entry in fitting}
    if not fitting:
        status = "no-fit"
    elif len(answer_sets) != 1:
        status = "ambiguous"
    elif len(fitting) == 1:
        status = "unique-pipeline"
    else:
        status = "unique-answer"

    tests = self_tests()
    traces = []
    if len(question["questions"]) > 1:
        for entry in fitting:
            _, trace = evaluate(entry["pipeline"], question["questions"][1]["inputs"])
            trace["expression"] = entry["expression"]
            traces.append(trace)

    report = {
        "method": "independent standard-library binary32 enumeration; no workbench imports or expectation files",
        "question": str(question_path),
        "question_sha256": sha256(question_path),
        "candidate_count": len(pipelines),
        "example_count": len(examples),
        "question_count": len(questions),
        "independent_status": status,
        "independent_fitting_count": len(fitting),
        "independent_unique_answer_sets": len(answer_sets),
        "fitting": [{"expression": entry["expression"], "answers": entry["answers"]} for entry in fitting],
        "holdout_1_traces": traces,
        "reference_self_tests": tests,
        "all_reference_self_tests_passed": all(test["passed"] for test in tests),
        "roads": {},
    }

    all_match = True
    for item in args.road_output:
        road, separator, path = item.partition("=")
        if not separator or not road or not path:
            raise ValueError("--road-output must be ROAD=JSON")
        comparison = compare_road(path, report)
        report["roads"][road] = comparison
        all_match = all_match and comparison["matches_independent"]
    report["all_roads_match_independent"] = all_match
    print(json.dumps(report, indent=2))
    return 0 if all_match and report["all_reference_self_tests_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
