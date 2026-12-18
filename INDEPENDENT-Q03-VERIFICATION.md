# Independent q03 verification

2026-12-18 (UTC). Evidence: [`evidence/independent-q03-20261218T0621Z/`](evidence/independent-q03-20261218T0621Z/).

## Verdict

The unresolved question was q03 holdout 1; the current suite defines q01–q06 and no q07. An independent,
standard-library, bit-level enumeration of the raw question confirms a **DML execution mismatch**, not a change in
the inferred fitting expressions.

It also corrects one description of the result: q03 is **`unique-answer`, not `unique-pipeline`**. Three pipelines
fit all 20 examples and agree on the 10 supplied holdouts. The hidden expression is one of those three; these
examples do not identify it uniquely.

| Road | Evidence | Fitting pipelines | Holdout bits against the independent enumeration | Reported placement |
|---|---|---:|---|---|
| CPU | fresh run | 3 | all 10 match | not applicable (`null`) |
| ROCm | preserved run, not rerun here | 3 | all 10 match | `true` |
| DirectML | fresh run | 3 | 9 match; holdout 1 is `0x00000001` instead of `0x00000003` | `true` |

The fresh DirectML `ask` command exited 0 because it found one answer set and clean placement. The independent
comparator exited 1 because the executed holdout bits are wrong. **Clean placement is not numerical correctness.**

## Independent holdout-1 trace

Inputs are the binary32 words `0x00000001`, `0x00000002`, and `0x00000003` (positive subnormals). Every operation
below returns an original input word; no host floating-point result is rounded back to binary32.

| Fitting expression | Independent middle | Independent second inputs | Independent answer | Fresh DirectML answer |
|---|---|---|---|---|
| `max3_f32(x0, min3_f32(x0, x1, x2), x2)` | `0x00000001` | `1, 1, 3` | `0x00000003` | `0x00000001` |
| `med3_f32(x0, max3_f32(x0, x1, x2), x2)` | `0x00000003` | `1, 3, 3` | `0x00000003` | `0x00000001` |
| `max3_f32(x0, med3_f32(x0, x1, x2), x2)` | `0x00000002` | `1, 2, 3` | `0x00000003` | `0x00000001` |

The second-input columns above show the words as `1`, `2`, and `3` for readability; their exact bits are
`0x00000001`, `0x00000002`, and `0x00000003`.

This isolates the discrepancy to the DirectML road at road level. This check does not identify the responsible
internal DirectML primitive and does not claim to map every DirectML numerical hole.

## Method and independence

[`tests/independent_q03.py`](tests/independent_q03.py) uses only Python's standard library. It does not import
`bitfaithful`, NumPy, or PyTorch, and it reads no `expected/` file and no suite `summary.json`. Its inputs are the
raw question and, optionally, the roads' reported JSON outputs.

- It independently enumerates all `3 × 3 × 3 = 27` two-operation pipelines and all three replacement positions.
- FMin/FMax implement the supplied writer's instruction definitions directly from binary32 words, including NaN
  payloads, signed zeros, infinities, and subnormals.
- Med3 independently implements the writer's documented NaN-to-Min3 case and
  `FMax(FMin(a,b), FMin(FMax(a,b),c))` otherwise.
- Nine reference self-tests cover subnormal order, signed zeros, NaN beside a number, two-NaN payload selection,
  and Med3's NaN case. All pass.
- Raw question SHA-256:
  `a9a4480d09f21cd31c5dda2bc888b6c79560ae483eb2e7d8c1dc6c781b704c01`.

The independent result is 27 candidates, 3 fitting pipelines, and 1 answer set. CPU and preserved ROCm have zero
differences from that result. DirectML has exactly three reported differences: one for each fitting expression,
all at holdout index 1, all expecting `0x00000003` and receiving `0x00000001`.

## Reproduce the comparison

From the project root, with any Python that provides the standard library:

```bat
python -B tests/independent_q03.py --question evidence/independent-q03-20261218T0621Z/question.q03.json --road-output cpu=evidence/independent-q03-20261218T0621Z/cpu-q03.json --road-output rocm=evidence/independent-q03-20261218T0621Z/rocm-q03.preserved.json
```

Expected exit code: **0**, with empty difference lists.

```bat
python -B tests/independent_q03.py --question evidence/independent-q03-20261218T0621Z/question.q03.json --road-output dml=evidence/independent-q03-20261218T0621Z/dml-q03.json
```

Expected exit code: **1**, because the comparator detects the preserved DirectML mismatch. This is a numerical
mismatch result, not a script crash. See [`verification-exits.txt`](evidence/independent-q03-20261218T0621Z/verification-exits.txt).

## Evidence files

- [Raw q03 question](evidence/independent-q03-20261218T0621Z/question.q03.json)
- [Fresh CPU output](evidence/independent-q03-20261218T0621Z/cpu-q03.json)
- [Preserved ROCm output](evidence/independent-q03-20261218T0621Z/rocm-q03.preserved.json)
- [Fresh DirectML output](evidence/independent-q03-20261218T0621Z/dml-q03.json)
- [Independent CPU/ROCm comparison](evidence/independent-q03-20261218T0621Z/independent-cpu-rocm.json)
- [Independent DirectML comparison](evidence/independent-q03-20261218T0621Z/independent-dml.json)
- [SHA-256 manifest](evidence/independent-q03-20261218T0621Z/SHA256SUMS.txt)

## Scope

This verifies q03 and the reported road outputs only. It does not demonstrate natural-language understanding,
arbitrary reverse learning, matrix products, softmax, convolutions, or a unique recoverable hidden pipeline.
