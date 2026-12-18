"""Black-box open-question tests for ``python -m bitfaithful ask``.

Question files use neutral IDs and contain only raw-bit examples and unseen inputs. Hidden pipelines and independent
NumPy expectations live in a separate ``expected/`` folder and each expectation is written only AFTER its command
has finished. Expected answers use ``arithcheck``'s independent definitions, never ``arithmetic.py``'s tensor steps.

Run with the Python for the desired road::

    python -B tests/open_questions.py --road cpu --out C:/path/to/new-result-folder
    python -B tests/open_questions.py --road rocm --out C:/path/to/new-result-folder
    python -B tests/open_questions.py --road dml --out C:/path/to/new-result-folder

The output folder must not exist. Questions, raw answers, expectations, and checks are preserved in separate
subfolders. The suite checks the current judge contract, including exit 4, definition answers, fit-set agreement,
and per-pipeline verdicts. A correct exit 4 does NOT make wrong road bits pass: independent numerical checks remain
required. The process ends 0 only when every contract and numerical expectation holds; otherwise it ends 1.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bitfaithful import arithcheck as ac

REF = {
    "min3_f32": lambda a, b, c: ac.ref_min(ac.ref_min(a, b), c),
    "max3_f32": lambda a, b, c: ac.ref_max(ac.ref_max(a, b), c),
    "med3_f32": ac.ref_med3_f32,
    "min3_u32": lambda a, b, c: ac.ref_unsigned(a, b, c, "min"),
    "max3_u32": lambda a, b, c: ac.ref_unsigned(a, b, c, "max"),
    "med3_u32": lambda a, b, c: ac.ref_unsigned(a, b, c, "med"),
    "bfi": ac.ref_bfi,
    "alignbyte": ac.ref_alignbyte,
    "pk_min_f16": ac.ref_min,
    "pk_max_f16": ac.ref_max,
}
GROUP_SIZE = {"f32": 3, "u32": 5, "f16": 2}


def ref_eval(pipeline, xs):
    first, second, replace = pipeline
    middle = REF[first](*xs)
    if second is None:
        return middle
    args = list(xs)
    args[replace] = middle
    return REF[second](*args)


def expression(pipeline, arity):
    first, second, replace = pipeline
    names = ["x%d" % i for i in range(arity)]
    inner = "%s(%s)" % (first, ", ".join(names))
    if second is None:
        return inner
    args = list(names)
    args[replace] = inner
    return "%s(%s)" % (second, ", ".join(args))


def words(a, kind):
    a = np.ascontiguousarray(a)
    if kind == "f32":
        return a.reshape(-1).view(np.uint32)
    if kind == "f16":
        return a.reshape(-1).view(np.uint16)
    return a.reshape(-1).view(np.uint32)


def fmt(value, kind):
    return ("0x%%0%dx" % (8 if kind in ("f32", "u32") else 4)) % int(value)


def make_xs(rows, kind):
    a = np.asarray(rows, dtype=np.int64)
    if a.ndim != 2:
        raise ValueError("input rows must form a matrix")
    if kind == "f32":
        return [np.ascontiguousarray(a[:, i].astype(np.uint32).view(np.float32)) for i in range(a.shape[1])]
    if kind == "f16":
        return [np.ascontiguousarray(a[:, i].astype(np.uint16).view(np.float16)) for i in range(a.shape[1])]
    return [ac.as_i32(a[:, i]) for i in range(a.shape[1])]


def F(value):
    return int(np.array([value], dtype=np.float32).view(np.uint32)[0])


def F16(value):
    return int(np.array([value], dtype=np.float16).view(np.uint16)[0])


def H(text):
    return int(text, 0)


def random_f32_rows(rng, n):
    values = rng.uniform(-100.0, 100.0, size=(n, 3)).astype(np.float32)
    return words(values, "f32").reshape(n, 3).astype(np.int64).tolist()


def write_json(path, value):
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, indent=2)
        f.write("\n")


def question_object(name, kind, steps, example_xs, example_y, question_xs):
    example_words = [words(x, kind) for x in example_xs]
    question_words = [words(x, kind) for x in question_xs]
    output_words = words(example_y, kind)
    return {
        "name": name,
        "kind": kind,
        "steps": steps,
        "examples": [
            {
                "inputs": [fmt(example_words[i][case], kind) for i in range(len(example_xs))],
                "output": fmt(output_words[case], kind),
            }
            for case in range(len(output_words))
        ],
        "questions": [
            {"inputs": [fmt(question_words[i][case], kind) for i in range(len(question_xs))]}
            for case in range(len(question_words[0]))
        ],
    }


def run_command(question_path, road, card_name):
    cmd = [sys.executable, "-B", "-m", "bitfaithful", "ask", str(question_path),
           "--road", road, "--card-name", card_name]
    env = dict(os.environ, VSLANG="1033", DOTNET_CLI_UI_LANGUAGE="en", LC_ALL="C.UTF-8",
               PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    flags = 0x08000000 | 0x00004000 if os.name == "nt" else 0
    try:
        p = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding="utf-8", errors="replace", creationflags=flags, timeout=240)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired as e:
        output = e.stdout or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", "replace")
        return "timeout", output + "\nTIMEOUT after 240 seconds\n"


def placement_ok(data, road):
    if not isinstance(data, dict) or "placement_clean" not in data:
        return False
    expected = None if road == "cpu" else True
    return data["placement_clean"] is expected


def judge_block(data):
    if not isinstance(data, dict) or not isinstance(data.get("judge"), dict):
        return {}
    return data["judge"]


def expected_exit(data, mode):
    """The current ask contract: placement 2, definition mismatch 4, then the mode's 0 or 1."""
    judge = judge_block(data)
    if not isinstance(judge.get("agrees_with_definition"), bool):
        return None
    if data.get("placement_clean") is False:
        return 2
    if judge["agrees_with_definition"] is False:
        return 4
    return 0 if mode == "positive" else 1


def common_judge_checks(data, rc, mode):
    """Check the new judge contract without turning a numerical mismatch into a pass."""
    judge = judge_block(data)
    entries = data.get("fitting", []) if isinstance(data, dict) else []
    verdicts_match = True
    for entry in entries:
        answers = entry.get("answers")
        definition = entry.get("definition_answers")
        verdict = entry.get("judge", "")
        if not isinstance(definition, list):
            verdicts_match = False
            continue
        same = answers == definition
        if same != (verdict == "bit-identical"):
            verdicts_match = False
        if not same and not verdict.startswith("DIFFERS at holdout "):
            verdicts_match = False
    sets_clean = judge.get("fit_by_road_only") == [] and judge.get("fit_by_definition_only") == []
    all_bits_match = all(entry.get("answers") == entry.get("definition_answers") for entry in entries)
    expected_agreement = sets_clean and all_bits_match
    return {
        "judge_block_present": bool(judge) and isinstance(judge.get("agrees_with_definition"), bool),
        "exit_matches_current_contract": rc == expected_exit(data, mode),
        "per_pipeline_verdicts_match_bits": verdicts_match,
        "judge_flag_matches_reported_evidence": judge.get("agrees_with_definition") is expected_agreement,
    }


def check_positive(data, expected, road):
    fitting = data.get("fitting", []) if isinstance(data, dict) else []
    hidden = [entry for entry in fitting if entry.get("expression") == expected["expression"]]
    judge = judge_block(data)
    return {
        "unique_status": isinstance(data, dict) and data.get("status") in ("unique-pipeline", "unique-answer"),
        "placement_as_expected": placement_ok(data, road),
        "one_answer_set": isinstance(data, dict) and data.get("unique_answer_sets") == 1,
        "hidden_pipeline_fits": len(hidden) == 1,
        "hidden_pipeline_fits_definition": expected["expression"] in judge.get("fitting_by_definition", []),
        "holdout_bits_bit_identical": bool(hidden) and hidden[0].get("answers") == expected["answers"],
        "definition_answers_match_independent": bool(hidden) and hidden[0].get("definition_answers") == expected["answers"],
    }


def check_ambiguous(data, expected, road):
    fitting = data.get("fitting", []) if isinstance(data, dict) else []
    actual_sets = {tuple(entry.get("answers", [])) for entry in fitting}
    expected_sets = {tuple(v) for v in expected["answer_sets"]}
    return {
        "ambiguous_status": isinstance(data, dict) and data.get("status") == "ambiguous",
        "placement_as_expected": placement_ok(data, road),
        "all_three_operations_fit": isinstance(data, dict) and data.get("fitting_count") == 3,
        "definition_fit_count_matches": len(judge_block(data).get("fitting_by_definition", [])) == 3,
        "different_holdout_answers": isinstance(data, dict) and data.get("unique_answer_sets", 0) > 1,
        "independent_answer_sets_match": actual_sets == expected_sets,
    }


def check_no_fit(data, road):
    judge = judge_block(data)
    return {
        "no_fit_status": isinstance(data, dict) and data.get("status") == "no-fit",
        "placement_as_expected": placement_ok(data, road),
        "zero_fitting_pipelines": isinstance(data, dict) and data.get("fitting_count") == 0,
        "zero_answer_sets": isinstance(data, dict) and data.get("unique_answer_sets") == 0,
        "definition_also_has_no_fit": (judge.get("fitting_by_definition") == [] and
                                       judge.get("fit_by_road_only") == [] and
                                       judge.get("fit_by_definition_only") == []),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--road", required=True, choices=["cpu", "rocm", "dml"])
    p.add_argument("--out", required=True)
    p.add_argument("--card-name", default="RX 9070 XT")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    question_dir = out / "questions"
    expected_dir = out / "expected"
    output_dir = out / "outputs"
    for folder in (question_dir, expected_dir, output_dir):
        folder.mkdir()
    rng = np.random.default_rng(20261218)
    results = []

    def case(name, label, kind, steps, example_rows, question_rows, mode,
             hidden=None, example_y=None, expected=None):
        example_xs = make_xs(example_rows, kind)
        question_xs = make_xs(question_rows, kind)
        if hidden is not None:
            example_y = ref_eval(hidden, example_xs)
            expected_y = ref_eval(hidden, question_xs)
            expected = {
                "expression": expression(hidden, len(example_xs)),
                "answers": [fmt(v, kind) for v in words(expected_y, kind)],
            }
        elif expected is None:
            raise ValueError("a non-hidden case needs its independent expectation")
        arity = len(example_xs)
        group_size = GROUP_SIZE[kind]
        candidate_count = group_size if steps == 1 else group_size * group_size * arity
        expected = dict(expected)
        expected["counts"] = {
            "candidates_tested": candidate_count,
            "example_count": len(example_rows),
            "question_count": len(question_rows),
        }
        q = question_object(name, kind, steps, example_xs, example_y, question_xs)
        question_path = question_dir / (name + ".json")
        expected_path = expected_dir / (name + ".json")
        output_path = output_dir / (name + ".txt")
        write_json(question_path, q)
        rc, raw = run_command(question_path, args.road, args.card_name)
        with open(output_path, "x", encoding="utf-8", newline="\n") as f:
            f.write(raw)
        # The current expectation does not exist while the command is running.
        write_json(expected_path, expected)
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = None
        if mode == "positive":
            checks = check_positive(data, expected, args.road)
        elif mode == "ambiguous":
            checks = check_ambiguous(data, expected, args.road)
        else:
            checks = check_no_fit(data, args.road)
        checks.update(common_judge_checks(data, rc, mode))
        checks.update({
            "candidate_count": isinstance(data, dict) and data.get("candidates_tested") == candidate_count,
            "example_count": isinstance(data, dict) and data.get("example_count") == len(example_rows),
            "question_count": isinstance(data, dict) and data.get("question_count") == len(question_rows),
            "neutral_name": isinstance(data, dict) and data.get("name") == name,
        })
        passed = all(checks.values())
        results.append({
            "name": name,
            "label": label,
            "passed": passed,
            "returncode": rc,
            "checks": checks,
            "question": question_path.relative_to(out).as_posix(),
            "expected": expected_path.relative_to(out).as_posix(),
            "output": output_path.relative_to(out).as_posix(),
        })
        print("%s (%s): %s (exit %s) %s" % (name, label, "PASS" if passed else "FAIL", rc,
              ", ".join(k for k, v in checks.items() if not v) or "all checks passed"))

    # q01: one unknown f32 operation, with normal, special, all-NaN, and subnormal holdouts.
    med_examples = [
        [F(1), F(2), F(3)], [F(3), F(1), F(2)], [H("0x7fc00000"), F(5), F(4)],
        [H("0x80000000"), H("0x80000000"), H("0")], [H("0x7f800000"), F(1), F(2)],
        [H("0x7fc00123"), H("0x7fa00000"), F(4)], [F(5), F(1), F(4)], [F(2), F(2), F(1)],
    ] + random_f32_rows(rng, 6)
    med_questions = [
        [H("0x00000002"), H("0x00000001"), H("0")],
        [H("0x00000001"), H("0x00000002"), H("0x00000003")],
        [H("0x80000000"), H("0"), H("0x3f800000")],
        [H("0x7fc00123"), F(5), F(4)],
        [H("0x7fc00123"), H("0x7fa00000"), H("0x7f800001")],
        [F(3), F(1), F(2)],
    ] + random_f32_rows(rng, 3)
    case("q01", "inverse f32 median with special holdouts", "f32", 1,
         med_examples, med_questions, "positive", ("med3_f32", None, None))

    # q02: two unknown word operations; hidden bfi then alignbyte with the middle answer as lo.
    u32_examples = [
        [0, 0, 0], [0xFFFFFFFF, 0x12345678, 0x90ABCDEF], [0x80000000, 0x7FFFFFFF, 3],
        [0x01234567, 0x89ABCDEF, 1], [0xFFFFFFFF, 0, 0xFFFFFFFF],
    ] + rng.integers(0, 1 << 32, size=(12, 3), dtype=np.int64).tolist()
    u32_questions = [
        [0xDEADBEEF, 0x12345678, 2], [0, 0xFFFFFFFF, 3], [0x80000001, 0x7FFFFFFE, 1],
    ] + rng.integers(0, 1 << 32, size=(6, 3), dtype=np.int64).tolist()
    case("q02", "composed u32 bit insert and byte align", "u32", 2,
         u32_examples, u32_questions, "positive", ("bfi", "alignbyte", 1))

    # q03: two unknown f32 operations; examples avoid subnormals, holdouts deliberately include them and all-NaN input.
    f32_examples = [
        [F(1), F(2), F(3)], [F(3), F(2), F(1)], [F(-1), F(5), F(2)],
        [H("0x7f800000"), F(1), F(2)], [H("0x7fc00000"), F(5), F(4)],
        [H("0x80000000"), H("0x80000000"), H("0")], [F(7), F(7), F(1)], [F(2), F(2), F(2)],
        [H("0x7fc00123"), F(1), F(2)], [H("0xff800000"), H("0"), H("0x7f800000")],
        [F(-3), F(-2), F(-1)], [F(10), F(-4), F(6)],
    ] + random_f32_rows(rng, 8)
    f32_questions = [
        [H("0x00000002"), H("0x00000001"), H("0")],
        [H("0x00000001"), H("0x00000002"), H("0x00000003")],
        [F(4), F(1), F(3)], [H("0x7fc00000"), F(2), F(1)],
        [H("0x7fc00123"), H("0x7fa00000"), H("0x7f800001")],
        [H("0x80000000"), H("0"), H("0x80000000")], [F(-5), F(8), F(2)],
    ] + random_f32_rows(rng, 3)
    case("q03", "composed f32 minimum and maximum", "f32", 2,
         f32_examples, f32_questions, "positive", ("min3_f32", "max3_f32", 1))

    # q04: equal inputs cannot distinguish min, max, and median; different holdouts must remain ambiguous.
    ambiguous_examples = [[F(1), F(1), F(1)], [F(2), F(2), F(2)],
                          [H("0x80000000"), H("0x80000000"), H("0x80000000")]]
    ambiguous_questions = [[F(1), F(2), F(3)], [F(3), F(1), F(2)],
                           [H("0x80000000"), H("0"), H("0")]]
    ambiguous_xs = make_xs(ambiguous_questions, "f32")
    answer_sets = []
    for op in ("min3_f32", "max3_f32", "med3_f32"):
        answer_sets.append([fmt(v, "f32") for v in words(REF[op](*ambiguous_xs), "f32")])
    ambiguous_y = make_xs(ambiguous_examples, "f32")[0]
    case("q04", "underdetermined f32 operation", "f32", 1,
         ambiguous_examples, ambiguous_questions, "ambiguous",
         example_y=ambiguous_y, expected={"answer_sets": answer_sets})

    # q05: every one- or two-step word pipeline answers zero here; all-ones output has no fit. This uses two steps.
    no_fit_y = ac.as_i32(np.array([0xFFFFFFFF], dtype=np.int64))
    case("q05", "impossible composed u32 examples", "u32", 2, [[0, 0, 0]], [[1, 2, 3]], "no-fit",
         example_y=no_fit_y, expected={"status": "no-fit"})

    # q06: two unknown f16 operations, with signed zeros and distinct NaN payloads but no subnormal holdouts.
    f16_examples = [
        [F16(1), F16(2)], [F16(2), F16(1)], [H("0x7e00"), F16(3)],
        [H("0x8000"), H("0x8000")], [H("0x7c00"), F16(1)],
        [H("0x7e12"), H("0x7d00")], [F16(-2), F16(4)], [F16(3), F16(3)],
    ]
    f16_questions = [
        [F16(4), F16(1)], [F16(-3), F16(2)], [H("0x7e12"), F16(1)],
        [F16(2), H("0x7d00")], [H("0x8000"), H("0")], [H("0"), H("0x8000")],
        [H("0x7e12"), H("0x7d00")],
    ]
    case("q06", "composed f16 operations with NaN payloads", "f16", 2,
         f16_examples, f16_questions, "positive", ("pk_min_f16", "pk_max_f16", 0))

    summary = {
        "road": args.road,
        "passed": sum(r["passed"] for r in results),
        "total": len(results),
        "all_passed": all(r["passed"] for r in results),
        "cases": results,
    }
    write_json(out / "summary.json", summary)
    print("summary: %d/%d passed; %s" % (summary["passed"], summary["total"], out / "summary.json"))
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
