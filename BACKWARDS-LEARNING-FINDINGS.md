# Backwards-learning stage findings

2026-12-18 (UTC). Fresh evidence: [`evidence/backwards-stage-20261218T063824Z/`](evidence/backwards-stage-20261218T063824Z/).

## What was stale, and what changed

`tests/open_questions.py` still hard-coded the old exit-0/exit-1 expectations and did not inspect the `judge` block
added to `ask`. The suite now derives the expected exit from the current contract:

1. unclean placement → 2;
2. road/definition disagreement → 4;
3. otherwise the question mode's result → 0 for a unique answer, 1 for ambiguity or no fit.

It now checks the judge block, per-pipeline verdicts against `answers` and `definition_answers`, fit-set symmetry,
the hidden pipeline's presence in `fitting_by_definition`, and definition answers against the suite's independent
NumPy expectations. Placement-key presence is checked explicitly on every road.

**A correct exit 4 does not make wrong road bits pass.** The independent numerical checks remain mandatory and
`passed` still requires every check. Detector correctness and numerical correctness are reported separately.

## Fresh results

| Road | Suite result | Suite exit | q03 `ask` exit | q03 judge | Numerical result |
|---|---:|---:|---:|---|---|
| CPU | 6/6 | 0 | 0 | agrees | Every checked bit matches |
| ROCm | 6/6 | 0 | 0 | agrees; placement clean | Every checked bit matches |
| DirectML | 5/6 | 1 | **4** | **disagrees; placement clean** | Only `holdout_bits_bit_identical` fails |

q04's ambiguity and q05's no-fit remain expected exit-1 results and pass on every road. All six questions and their
expectation files are byte-identical across the three roads; see `cross-road-validation.json`.

## The q03 finding

q03 is **`unique-answer`, not `unique-pipeline`**. Three pipelines fit all 20 examples and agree on the road's ten
holdout answers. The road and definition fitting sets are identical: there are no road-only or definition-only
fits.

At holdout index 1, the inputs are binary32 words `0x00000001`, `0x00000002`, and `0x00000003`:

- every one of the three road answers is `0x00000001`;
- every corresponding `definition_answers` entry is `0x00000003`;
- every per-pipeline verdict is `DIFFERS at holdout 1`;
- the definition answers match the suite's independent NumPy expectation;
- reported placement is clean.

Thus the new stage detects and reports the numerical mismatch itself with exit 4. The DirectML numerical failure
remains open and unchanged; it has not been patched or converted into a pass.

## Independence and limits

The suite's NumPy expectations come from `arithcheck.ref_*`, independently of `arithmetic.py`'s tensor steps, but
`ask`'s judge uses that same reference source. The separate anchor is `tests/independent_q03.py`: it uses only the
Python standard library, imports no project code, and reads no `expected/` file or suite summary. Its reference
self-tests pass. It finds zero CPU/ROCm differences and exactly three DirectML differences—one per fitting
pipeline, all at holdout index 1.

This demonstrates bounded backwards inference over the documented one- and two-operation candidate groups. It does
not demonstrate natural-language understanding, arbitrary reverse learning, model-weight learning, matrix products,
softmax, or convolutions.

## Evidence

- [CPU summary](evidence/backwards-stage-20261218T063824Z/cpu/summary.json)
- [ROCm summary](evidence/backwards-stage-20261218T063824Z/rocm/summary.json)
- [DirectML summary](evidence/backwards-stage-20261218T063824Z/dml/summary.json)
- [DirectML q03 output](evidence/backwards-stage-20261218T063824Z/dml/outputs/q03.txt)
- [Cross-road assertions](evidence/backwards-stage-20261218T063824Z/cross-road-validation.json)
- [Independent CPU/ROCm comparison](evidence/backwards-stage-20261218T063824Z/independent-cpu-rocm.json)
- [Independent DirectML comparison](evidence/backwards-stage-20261218T063824Z/independent-dml.json)
- [Earlier independent q03 investigation](INDEPENDENT-Q03-VERIFICATION.md)
- [Evidence SHA-256 manifest](evidence/backwards-stage-20261218T063824Z/SHA256SUMS.txt)
