"""Open questions over bit examples: infer a one- or two-operation pipeline and answer unseen inputs.

This is a new interface, separate from ``run``'s single named operation. A question file contains no operation
name and no expected holdout answers::

    {
      "name": "optional human-readable name",
      "kind": "f32",                 // f32, f16, or u32; values are raw bits
      "steps": 2,                    // one or two operations from the compatible group
      "examples": [
        {"inputs": ["0x3f800000", "0x40000000", "0x40400000"], "output": "0x40000000"}
      ],
      "questions": [
        {"inputs": ["0x40400000", "0x3f800000", "0x40000000"]}
      ]
    }

For two steps, the first operation takes the original inputs. The second takes the original inputs with one
position replaced by the first answer; every replacement position is tried. Only operations whose complete input
signature is the requested kind form a group: three f32 operations, five three-word u32 operations, or two f16
operations. Every example and answer is compared bit for bit, including NaN payloads and signed zero.

The command prints JSON. Status is ``unique-pipeline`` when one pipeline fits, ``unique-answer`` when several fit
but all give the same holdout bits, ``ambiguous`` when fitting pipelines give different holdout bits, and
``no-fit`` when no pipeline explains the examples. Exit codes: 0 for a unique holdout answer, 1 for no fit or
ambiguity, 4 when the road's answers differ from AMD's definition (taking precedence over 0 or 1), 2 when a card
run was not clean (taking precedence over all of those), 3 for refusal, and 64 for wrong use.
``placement_clean`` is null on the processor road, where card placement is not applicable. Fitting comes only from
the supplied examples on the chosen road; no hidden answer is read. Only AFTER the road has answered does the judge
compute the same pipelines with its independent definitions (``arithcheck``'s ``ref_*``): its ``judge`` block says
which pipelines fit by the definitions and whether every holdout bit of the road agrees. A clean placement alone is
not a right answer: on DirectML the comparisons treat tiny (subnormal) single-precision numbers as zero, so a road
can run fully on the card and still answer wrong bits; the judge catches that.
"""
import json

import numpy as np
import torch

from . import arithcheck as ac
from . import arithmetic as ar
from .device import Refusal, pick


class Usage(Exception):
    pass


WIDTH = {"f32": 32, "f16": 16, "u32": 32}
DTYPE = {"f32": np.float32, "f16": np.float16, "u32": np.int32}


def parse_bits(value, kind):
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise Usage("bit values must be integers or strings, got %r" % (value,))
    try:
        bits = int(value.strip(), 0) if isinstance(value, str) else value
    except ValueError:
        raise Usage("not a bit value: %r" % (value,))
    width = WIDTH[kind]
    if not 0 <= bits < (1 << width):
        raise Usage("%r does not fit in %d bits" % (value, width))
    if kind == "f32":
        scalar = np.array([bits], dtype=np.uint32).view(np.float32)[0]
    elif kind == "f16":
        scalar = np.array([bits], dtype=np.uint16).view(np.float16)[0]
    else:
        scalar = np.int32(bits - (1 << 32) if bits >= 1 << 31 else bits)
    return scalar, bits


def format_bits(bits, kind):
    return ("0x%%0%dx" % (WIDTH[kind] // 4)) % bits


def load_question(path, ops):
    try:
        with open(path, "r", encoding="utf-8") as f:
            q = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise Usage("cannot read question file: %s" % e)
    if not isinstance(q, dict):
        raise Usage("the question file must contain one JSON object")
    allowed = {"name", "kind", "steps", "examples", "questions"}
    unknown = set(q) - allowed
    if unknown:
        raise Usage("unknown question fields (operation names and expected answers are not accepted): %s"
                    % ", ".join(sorted(unknown)))
    kind = q.get("kind")
    if kind not in WIDTH:
        raise Usage("kind must be f32, f16, or u32")
    steps = q.get("steps")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps not in (1, 2):
        raise Usage("steps must be 1 or 2")
    group = [(op, ins) for op, ins in ops.items() if ins and all(k == kind for _, k in ins)]
    if len(group) < 2:
        raise Usage("kind %s has no compatible operation group" % kind)
    arity = len(group[0][1])
    if any(len(ins) != arity for _, ins in group):
        raise Usage("the compatible operations do not have one input signature")

    def read_cases(key, want_output):
        cases = q.get(key)
        if not isinstance(cases, list) or not cases:
            raise Usage("%s must be a non-empty list" % key)
        parsed = []
        for i, case in enumerate(cases):
            if not isinstance(case, dict):
                raise Usage("%s case %d must be an object" % (key, i))
            expected_keys = {"inputs", "output"} if want_output else {"inputs"}
            if set(case) != expected_keys:
                raise Usage("%s case %d must have exactly %s" % (key, i, ", ".join(sorted(expected_keys))))
            raw = case["inputs"]
            if not isinstance(raw, list) or len(raw) != arity:
                raise Usage("%s case %d takes %d inputs" % (key, i, arity))
            values, bits = zip(*(parse_bits(v, kind) for v in raw))
            output = None
            if want_output:
                _, output = parse_bits(case["output"], kind)
            parsed.append((list(values), output, list(bits)))
        return parsed

    examples = read_cases("examples", True)
    questions = read_cases("questions", False)
    return q, kind, steps, group, examples, questions


def stack_inputs(cases, arity, kind):
    return [np.ascontiguousarray([case[0][i] for case in cases], dtype=DTYPE[kind]) for i in range(arity)]


def tensor_bits(t, kind):
    a = np.ascontiguousarray(t.detach().cpu().numpy())
    if kind == "f32":
        words = a.reshape(-1).view(np.uint32)
    elif kind == "f16":
        words = a.reshape(-1).view(np.uint16)
    else:
        words = a.reshape(-1).view(np.uint32)
    return [int(v) for v in words]


DEFINITION = {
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


def definition_eval(pipeline, xs):
    """The same pipeline computed with the judge's independent definitions (numpy, AMD's instruction text)."""
    first, second, replace = pipeline
    middle = DEFINITION[first](*xs)
    if second is None:
        return middle
    args = list(xs)
    args[replace] = middle
    return DEFINITION[second](*args)


def array_bits(a, kind):
    words = np.ascontiguousarray(a).reshape(-1).view(np.uint16 if kind == "f16" else np.uint32)
    return [int(v) for v in words]


def judge(pipelines, fitting, entries, example_xs, question_xs, wanted, kind, ins):
    """After the road has answered: which pipelines fit by the definitions, and do the road's holdout bits agree."""
    by_definition = {}
    for pipeline in pipelines:
        if array_bits(definition_eval(pipeline, example_xs), kind) == wanted:
            by_definition[expression(pipeline, ins)] = pipeline
    agree = True
    for pipeline, entry in zip(fitting, entries):
        want = [format_bits(v, kind) for v in array_bits(definition_eval(pipeline, question_xs), kind)]
        differ = [i for i, (g, d) in enumerate(zip(entry["answers"], want)) if g != d]
        entry["definition_answers"] = want
        entry["judge"] = "bit-identical" if not differ else "DIFFERS at holdout %s" % ", ".join(map(str, differ))
        if differ:
            agree = False
    road_set = {entry["expression"] for entry in entries}
    missed = sorted(set(by_definition) - road_set)
    extra = sorted(road_set - set(by_definition))
    if missed or extra:
        agree = False
    return {
        "agrees_with_definition": agree,
        "fitting_by_definition": sorted(by_definition),
        "fit_by_road_only": extra,
        "fit_by_definition_only": missed,
    }


def make_pipelines(group, steps, arity):
    names = [op for op, _ in group]
    if steps == 1:
        return [(op, None, None) for op in names]
    return [(first, second, replace) for first in names for second in names for replace in range(arity)]


def expression(pipeline, ins):
    """A positional expression; each step's own input names are recorded separately."""
    first, second, replace = pipeline
    names = ["x%d" % i for i in range(len(ins))]
    inner = "%s(%s)" % (first, ", ".join(names))
    if second is None:
        return inner
    args = list(names)
    args[replace] = inner
    return "%s(%s)" % (second, ", ".join(args))


def pipeline_record(pipeline, ops):
    first, second, replace = pipeline
    records = [{"op": first, "inputs": [name for name, _ in ops[first]]}]
    if second is not None:
        records.append({"op": second, "inputs": [name for name, _ in ops[second]],
                        "previous_answer_replaces_input": replace})
    return {"steps": records}


def evaluate(pipeline, xs, step=None):
    first, second, replace = pipeline
    middle = getattr(ar, first)(*xs)
    if step is not None:
        step.out(middle)
    if second is None:
        return middle
    args = list(xs)
    args[replace] = middle
    out = getattr(ar, second)(*args)
    if step is not None:
        step.out(out)
    return out


def run_question(path, road, card_name, ops, one_line=False):
    indent = None if one_line else 2
    q, kind, steps, group, examples, questions = load_question(path, ops)
    ins = group[0][1]
    arity = len(ins)
    pipelines = make_pipelines(group, steps, arity)
    example_xs = stack_inputs(examples, arity, kind)
    question_xs = stack_inputs(questions, arity, kind)
    wanted = [case[1] for case in examples]

    card = None
    if road == "cpu":
        device = torch.device("cpu")
        device_name = "the processor"
    else:
        try:
            card = pick(road, card_name)
        except Refusal as e:
            print(json.dumps({"status": "refused", "reason": str(e)}, indent=indent))
            return 3
        device = card.device
        device_name = card.name.strip()

    def move(xs):
        if card is not None:
            return [card.put(torch.from_numpy(x)) for x in xs]
        return [torch.from_numpy(x).to(device) for x in xs]

    def compute(step=None):
        ex = move(example_xs)
        qs = move(question_xs)
        fitting = []
        for pipeline in pipelines:
            got = evaluate(pipeline, ex, step)
            if tensor_bits(got, kind) == wanted:
                fitting.append(pipeline)
        entries = []
        for pipeline in fitting:
            got = evaluate(pipeline, qs, step)
            answers = tensor_bits(got, kind)
            entries.append({
                "expression": expression(pipeline, ins),
                "pipeline": pipeline_record(pipeline, ops),
                "answers": [format_bits(v, kind) for v in answers],
            })
        return fitting, entries

    if card is None:
        fitting, entries = compute()
        placement_clean = None       # not applicable on the processor road, not an asserted success
        placement_reason = ""
    else:
        with card.step("ask") as step:
            fitting, entries = compute(step)
        placement_clean = step.on_card
        placement_reason = "" if placement_clean else step.why()
    verdict = judge(pipelines, fitting, entries, example_xs, question_xs, wanted, kind, ins)

    answer_sets = {tuple(entry["answers"]) for entry in entries}
    if not entries:
        status = "no-fit"
        code = 1
    elif len(answer_sets) == 1:
        status = "unique-pipeline" if len(entries) == 1 else "unique-answer"
        code = 0
    else:
        status = "ambiguous"
        code = 1
    if not verdict["agrees_with_definition"]:
        code = 4
    if placement_clean is False:
        code = 2
    result = {
        "name": q.get("name", ""),
        "status": status,
        "road": road,
        "device": device_name,
        "kind": kind,
        "steps": steps,
        "example_count": len(examples),
        "question_count": len(questions),
        "candidates_tested": len(pipelines),
        "fitting_count": len(entries),
        "unique_answer_sets": len(answer_sets),
        "placement_clean": placement_clean,
        "judge": verdict,
        "fitting": entries,
    }
    if placement_reason:
        result["placement_reason"] = placement_reason
    print(json.dumps(result, indent=indent))
    return code
