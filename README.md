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

## Run

From this folder, with a Python that has PyTorch for the road:

    python -X utf8 -m bitfaithful.arithcheck --road rocm --out results/arithcheck-rocm
    python -X utf8 -m bitfaithful.arithspeed --road dml --out results/arithspeed-dml

`--card-name` picks the card (default `RX 9070 XT`; exactly one adapter must match).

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
