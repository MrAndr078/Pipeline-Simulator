# Five-Stage Pipeline Simulator

## Made by :
### Abhik Sarak(11500324035)
### Aadipto Ghosh(11500324034)
### Rishita Saha(11500324028)
### Sris Upam Sarkar(11500324018)

This project simulates a simple processor with five pipeline stages: **IF, ID, EX, MEM, and WB**. It supports the commands `ADD`, `SUB`, `LOAD`, and `STORE` and compares execution with and without data forwarding.

## Running the simulator

We need Python 3.10 or later. Let's open a terminal in this folder and run:

```text
python pipeline_simulator.py
```

The program first asks for a positive clock period in nanoseconds (press Enter for the 1 ns default), then asks for initial register and memory values. Enter assignments separated by commas or spaces, or press Enter to skip either prompt.

Registers are named `R0` through `R7`; all are writable. Memory addresses must be non-negative integers; decimal and `0x` hexadecimal addresses are accepted. Values can be negative. Anything you don't initialize starts at zero.

Reports normally display integers in decimal. Values or addresses exceeding Python's decimal conversion limit are displayed exactly in hexadecimal instead.

Next, enter instructions one per line. Instructions are case-insensitive and commas are optional. Type `DONE` when the program is complete:

```text
1
R2=6, R3=2
100=25
LOAD R1, 100
STORE R1, 104
ADD R4, R1, R2
SUB R5, R4, R3
DONE
```

The first three lines answer the clock period, register, and memory prompts. In both modes this example finishes with `R1=25`, `R4=31`, `R5=29`, and memory `[104]=25`. Without forwarding, it takes 12 cycles with 4 stall cycles; with forwarding, it takes 8 cycles with no stalls.

The supported instructions are:

| Instruction | Effect |
| --- | --- |
| `ADD destination, left, right` | Add two registers and write the result to the destination. |
| `SUB destination, left, right` | Subtract the right register from the left and write the result to the destination. |
| `LOAD destination, address` | Load a value from a fixed memory address into a register. |
| `STORE source, address` | Store a register's value at a fixed memory address. |

The simulator prints a pipeline timeline and dependency report for each mode, followed by a comparison of total cycles, hazard stall cycles and seconds, cycles saved, and pipeline speedup. The report includes dependencies even when the value is available in time and no stall is needed. Both simulations use the same initial values and clock period; they must produce the same final registers and memory. Seconds are calculated from the selected clock period, not measured wall-clock time.

For larger programs, use `python pipeline_simulator.py --summary` to omit the full timeline and individual dependencies while retaining dependency counts, stall totals, final state, and the forwarding comparison. The full report remains the default.

## How the simulation works

- This is a data-hazard teaching model, not a general-purpose processor emulator. Its timing and speedup results apply only to the simplified assumptions below.
- Each instruction goes through all five stages, taking one cycle per stage when it isn't stalled. Stage actions execute in cycle order; WB writes are visible to ID in the same cycle.
- In the timeline, `STALL` marks a wait in decode and `IF*` marks a fetch held behind a stalled instruction.
- Without forwarding, a dependent instruction waits in decode until the earlier instruction reaches WB. Its write is visible to decode in that same cycle. Instructions behind it wait in fetch.
- With forwarding, arithmetic results are available to the following instruction's EX stage, and load results are available after MEM. An immediately dependent arithmetic instruction therefore requires one stall cycle after a load. An immediate `LOAD` to `STORE` data dependency needs no stall: the load result is forwarded from the MEM/WB pipeline register to the store's MEM stage.
- The simulator does not model branches or structural hazards. Instruction and data memory can be accessed in the same cycle.
- Memory is word-addressed. Reading an address that wasn't initialized returns zero.
- Hazard wait is reported per source dependency; waits may overlap. The total stall count counts each pipeline stall cycle only once.
- Forwarding preserves the data dependency, but can reduce its stall delay. The comparison assumes the same clock period in both modes and does not model any hardware cost or clock-period change from forwarding.
- For comparison, the sequential baseline assumes five cycles per instruction. Each cycle summary reports the baseline cycle count divided by that mode's pipelined cycle count. The forwarding comparison reports the cycle count without forwarding divided by the cycle count with forwarding. These are model comparisons, not measurements of a specific processor.
- For an empty program, speedup is undefined: reports show `N/A` and `SimulationResult.speedup` returns `None`.

## Running the tests

Run the test suite from this folder:

```text
python -m unittest discover -s tests -v
```
