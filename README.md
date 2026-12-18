# bitfaithful

One meaning per operation, bit for bit, on every road.

Machine-learning libraries name the same operation alike but answer it differently: one road runs it on the
graphics card, another quietly hands it to the processor, another rounds, flushes or breaks it. bitfaithful pins an
operation's meaning to one fixed reference, the instruction definition of the card itself, and writes the operation
from plain tensor steps that every road can carry. The same code then gives the same bits on every road, and a
judge checks every answer against the reference.

Author: ExCorvus.

## What is here

- `writer/` - ExCorvus's writer, its arithmetic piece: `xbox_arithmetic_fxd.hpp/.cpp` (with the text helpers it
  uses, `fxd_text.hpp/.cpp`). It writes eleven of AMD's card instructions with DXIL's own operations. It is the
  source the steps below follow. The files are unchanged copies.
- `bitfaithful/arithmetic.py` - the same eleven instructions written with the writer's same steps, in the same
  order, as tensor operations: smallest, largest and middle of three (decimal and unsigned whole numbers), the bit
  insert, the byte align, the lane choice by mask, and smallest and largest on pairs of half-precision numbers.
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
    python -m bitfaithful check --road R            the whole judge, into a result folder
    python -m bitfaithful speed --road R            the speed comparison, into a result folder

`run` takes one value per input, or a comma list (one case per place; a single value is used for every case).
Decimal numbers can be written as numbers (`1.5`, `-0`, `inf`, `nan`, `1e-40`) or as their bits (`0x7fc00001`);
words as whole numbers (`7`, `-1`, `0xffffffff`); a lane as `0` to `63`. `--road cpu` runs the same steps on the
processor. Each answer is printed with its bits and the judge's verdict against AMD's definition. Example:

    python -m bitfaithful run med3_f32 1,nan,-0 2,5,0x80000000 3,4,0 --road rocm

`check` and `speed` write `summary.txt` and a CSV file into `results/` (or `--out`); `check --n` sets the sample
size, `speed --quick` keeps to the smaller size. `--card-name` picks the card (default `RX 9070 XT`; exactly one
adapter must match).

Exit codes of `run`: 0 all right; 1 an answer differs from AMD's definition; 2 the step did not run cleanly on the
card; 3 refused (no matching card); 64 wrong use. `check` and `speed` end with 0 when the measurement finished (what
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

Operations bigger than single instructions (matrix products, softmax, convolutions), and a third library.
