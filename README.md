> **This is the real repository: [git.whibwhi.dev/ExCorvus/bitfaithful](https://git.whibwhi.dev/ExCorvus/bitfaithful).**
> Every copy elsewhere, including the one on GitHub, is only a mirror of it. Issues and changes belong here.

# bitfaithful

**Original work by ExCorvus.** Using it requires visible credit, not a side note: see [NOTICE.md](NOTICE.md).

> bitfaithful by ExCorvus - https://git.whibwhi.dev/ExCorvus/bitfaithful
>
> copysign-fxd by ExCorvus - https://git.whibwhi.dev/ExCorvus/copysign-fxd

One meaning per operation, bit for bit, on every road.

Machine-learning libraries name the same operation alike but answer it differently: one road runs it on the
graphics card, another quietly hands it to the processor, another rounds, flushes or breaks it. bitfaithful pins an
operation's meaning to one fixed reference, the instruction definition of the card itself, and writes the operation
from plain tensor steps that every road can carry. The same code then gives the same bits on every road, and a
judge checks every answer against the reference.

Author: ExCorvus.

## What is here

- `writer/` - from ExCorvus's writer fxd ([copysign-fxd](https://git.whibwhi.dev/ExCorvus/copysign-fxd), commit
  `8d3ccae`), its arithmetic piece: `xbox_arithmetic_fxd.hpp/.cpp` (with the text helpers it uses,
  `fxd_text.hpp/.cpp`), and copysign-fxd's own `NOTICE.md` and `LICENSE`. It writes eleven of AMD's card
  instructions with DXIL's own operations. It is the source the steps below follow. The files are unchanged copies
  of the published ones.
- `bitfaithful/arithmetic.py` - the same eleven instructions written with the writer's same steps, in the same
  order, as tensor operations: smallest, largest and middle of three (decimal and unsigned whole numbers), the bit
  insert, the byte align, the lane choice by mask, and smallest and largest on pairs of half-precision numbers.
- `bitfaithful/ask.py` - a new inverse-question interface: infer a one- or two-operation pipeline from raw-bit
  examples, answer unseen inputs, and report ambiguity or no fit instead of guessing.
- `tests/open_questions.py` - black-box open questions. Hidden pipelines and independent NumPy expectations are
  kept in separate files and are never passed to the command being tested.
- `bitfaithful/arithcheck.py` - the judge. It computes AMD's own instruction definitions independently (numpy on the
  processor; it never reuses the steps it judges) and compares every answer bit for bit: every special value against
  every other (signed zeros, subnormals, infinities, NaN payloads), then a large seeded random sample. It also records
  whether each step really ran on the card.
- `bitfaithful/arithspeed.py` - the steps timed against PyTorch's own way of the same maths, on the card, each way on
  its own fresh copy of the inputs (checked unchanged afterwards).
- `bitfaithful/device.py`, `common.py`, `report.py` - the frame: picks exactly one card by name, checks where every
  output lives and which operators fell back to the processor, writes `summary.txt` and CSV files.
- `evidence/` - the result files of the runs below.

## Roads

- Road A: PyTorch on ROCm (`--road rocm`).
- Road B: PyTorch on DirectML through torch-directml (`--road dml`).

## Command line

From this folder, with the Python that has PyTorch for the road (ROCm's for `rocm`, torch-directml's for `dml`):

    python -m bitfaithful roads                     which roads and cards this Python can reach
    python -m bitfaithful ops                       the eleven operations and what each one takes
    python -m bitfaithful run OP VALUES... --road R one operation on your own numbers, judged bit for bit
    python -m bitfaithful ask QUESTION.json --road R infer a pipeline from examples and answer unseen inputs
    python -m bitfaithful check --road R            the whole judge, into a result folder
    python -m bitfaithful speed --road R            the speed comparison, into a result folder

`run` takes one value per input, or a comma list (one case per place; a single value is used for every case).
Decimal numbers can be written as numbers (`1.5`, `-0`, `inf`, `nan`, `1e-40`) or as their bits (`0x7fc00001`);
words as whole numbers (`7`, `-1`, `0xffffffff`); a lane as `0` to `63`. `--road cpu` runs the same steps on the
processor. Each answer is printed with its bits and the judge's verdict against AMD's definition. Example:

    python -m bitfaithful run med3_f32 1,nan,-0 2,5,0x80000000 3,4,0 --road rocm

### Open questions

`ask` is a new inverse interface, not a natural-language parser. Its JSON file contains `kind` (`f32`, `f16`, or
`u32`), `steps` (1 or 2), raw-bit `examples` with `inputs` and `output`, and unseen `questions` with `inputs`.
Operation names and expected holdout answers are not accepted fields. The compatible candidates are the three f32
operations, the five three-word u32 operations, or the two f16 operations. For two steps, every ordered operation
pair and every position where the first answer can replace an original input is tried.

The JSON answer reports every fitting pipeline and its holdout bits. `unique-pipeline` means one pipeline fits;
`unique-answer` means several fit but agree on every holdout; `ambiguous` means they disagree; `no-fit` means no
pipeline explains the examples. It does not consult AMD's reference or a hidden answer while inferring. On card
roads, input, intermediate, and output placement is checked; `placement_clean` is null on the processor road.
After the road has answered, the `judge` block computes the same pipelines with the independent definitions and
reports which pipelines fit by them and whether every holdout bit agrees: a clean placement is not a right answer.

The black-box suite uses neutral question IDs and keeps hidden pipelines and independent NumPy expectations in a
separate `expected/` folder. Each expectation is written only after its command finishes. Run it into a new folder
(the folder must not exist):

    python -B tests/open_questions.py --road cpu --out C:/path/to/new-folder
    python -B tests/open_questions.py --road rocm --out C:/path/to/new-folder
    python -B tests/open_questions.py --road dml --out C:/path/to/new-folder

The suite now derives the expected exit from placement and the judge result (2, 4, then the mode's 0 or 1), and
checks the judge block, definition answers, fit sets, and per-pipeline verdicts. Numerical checks remain mandatory:
a correct exit 4 does not make wrong road bits pass. Fresh results, the exact q03 difference, and the independence
limits are recorded in [BACKWARDS-LEARNING-FINDINGS.md](BACKWARDS-LEARNING-FINDINGS.md).

An independent standard-library verifier and fresh CPU/DirectML evidence for q03 are preserved in
[INDEPENDENT-Q03-VERIFICATION.md](INDEPENDENT-Q03-VERIFICATION.md). The check confirms three fitting pipelines
(`unique-answer`, not `unique-pipeline`) and a DirectML-only holdout-bit mismatch with clean reported placement.
The step at fault is DirectML's comparison: it treats tiny (subnormal) single-precision numbers as zero, so for
`0x00000001, 0x00000002, 0x00000003` `max3_f32` answers `0x00000001` and `min3_f32` answers `0x00000003` (each keeps
its first input), while `med3_f32` happens to be right. `ask` now reports this itself (exit 4) instead of exit 0.

`check` and `speed` write `summary.txt` and a CSV file into `results/` (or `--out`); `check --n` sets the sample
size, `speed --quick` keeps to the smaller size. `--card-name` picks the card (default `RX 9070 XT`; exactly one
adapter must match).

Exit codes of `run`: 0 all right; 1 an answer differs from AMD's definition; 2 the step did not run cleanly on the
card; 3 refused (no matching card); 64 wrong use. `ask`: 0 one unique holdout answer; 1 ambiguous or no fit; 4 the
road's answers differ from AMD's definition (over 0 and 1); 2 the card run was not clean (over all of those); 3
refused; 64 wrong use. `check` and `speed` end with 0 when the measurement finished (what
it found is in `summary.txt`, differences as marks), 2 when it failed, 3 when it was refused.

## What the runs showed (AMD Radeon RX 9070 XT, 2026-12-18; files in `evidence/`)

- Road A: all eleven on the card, every answer bit-identical with AMD's definitions, NaN payloads included.
- Road B: all eleven on the card. Eight bit-identical in every case. Smallest, largest and middle of three decimal
  numbers differ only in cases with a very small (subnormal) input, none without one: this road turns subnormal
  inputs into zero before any step sees them (in comparison, minimum, addition and multiplication alike).
- On Road B, PyTorch's own way of several of the same operations runs on the processor or answers wrong; the
  steps here stay on the card and answer right. One shown fault of that road: `torch.median` along a dimension
  falls back to the processor, answers an empty tensor and writes into the memory of other tensors on the card.
- Speed: where a library has its own single instruction for the job, these steps are slower (each step is a trip
  through memory); where it has none (middle of three, unsigned comparisons) they are much faster.

## Not shown yet

Natural-language question understanding, operations beyond these one- and two-operation pipelines (matrix products,
softmax, convolutions), and a third library.

## Licence

GNU General Public License, version 3 or (at your option) any later version, with one additional term under the
licence's section 7(b): visible credit for ExCorvus in every work that uses bitfaithful. The term, the credit lines
and the credits for what bitfaithful stands on are in [NOTICE.md](NOTICE.md); the licence text is in
[LICENSE](LICENSE). The files in `writer/` are copysign-fxd's, under its own [NOTICE](writer/NOTICE.md).
