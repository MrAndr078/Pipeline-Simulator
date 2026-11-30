from contextlib import redirect_stdout
from io import StringIO
import subprocess
import sys
import unittest
from unittest.mock import patch

from pipeline_simulator import (
    Instruction,
    main,
    parse_clock_period,
    parse_initial_memory,
    parse_initial_registers,
    parse_instruction,
    print_comparison,
    print_report,
    simulate,
)


class PipelineSimulatorTests(unittest.TestCase):
    def test_arithmetic_uses_register_values_and_defaults_to_zero(self):
        program = [
            parse_instruction("ADD R3, R1, R2"),
            parse_instruction("SUB R4, R3, R1"),
        ]
        result = simulate(program, initial_registers={"R1": 9, "R2": 4})

        self.assertEqual(result.registers["R3"], 13)
        self.assertEqual(result.registers["R4"], 4)

    def test_load_store_use_word_addressed_memory(self):
        program = [
            parse_instruction("LOAD R1, 12"),
            parse_instruction("STORE R1, 16"),
        ]
        result = simulate(program, initial_memory={12: 27})

        self.assertEqual(result.registers["R1"], 27)
        self.assertEqual(result.memory[16], 27)

    def test_raw_hazard_inserts_stalls_until_producer_wb(self):
        program = [
            parse_instruction("ADD R1, R2, R3"),
            parse_instruction("SUB R4, R1, R5"),
        ]
        result = simulate(program, initial_registers={"R2": 6, "R3": 2, "R5": 3})

        self.assertEqual(result.registers["R4"], 5)
        self.assertEqual(len(result.hazards), 1)
        self.assertEqual(result.hazards[0].stalls, 2)
        self.assertEqual(result.data_hazard_stall_cycles, 2)
        self.assertEqual(result.pipeline_cycles, 8)

    def test_multiple_dependencies_report_waits_without_double_counting_stalls(self):
        program = [
            parse_instruction("ADD R1, R2, R3"),
            parse_instruction("ADD R6, R0, R0"),
            parse_instruction("ADD R2, R4, R5"),
            parse_instruction("ADD R7, R1, R2"),
        ]
        result = simulate(program)

        self.assertEqual(
            [hazard.wait_cycles for hazard in result.hazards],
            [0, 2],
        )
        self.assertEqual(result.data_hazard_stall_cycles, 2)

    def test_repeated_source_register_is_reported_once(self):
        result = simulate(
            [
                parse_instruction("ADD R1, R2, R3"),
                parse_instruction("ADD R4, R1, R1"),
            ]
        )

        self.assertEqual(len(result.hazards), 1)

    def test_instruction_objects_are_validated(self):
        with self.assertRaises(ValueError):
            Instruction("MUL", destination="R1", left="R2", right="R3")
        with self.assertRaises(ValueError):
            Instruction("ADD", destination="R1", left="R2", right="R3", address=12)
        with self.assertRaises(TypeError):
            simulate([object()])

    def test_initial_state_requires_integer_registers_and_memory(self):
        invalid_inputs = (
            ({"R1": 1.5}, None),
            ({"R1": True}, None),
            ({1: 2}, None),
            (None, {1.5: 2}),
            (None, {True: 2}),
            (None, {-1: 2}),
            (None, {1: 2.5}),
            (None, {1: False}),
        )
        for registers, memory in invalid_inputs:
            with self.subTest(registers=registers, memory=memory):
                with self.assertRaises(ValueError):
                    simulate([], registers, memory)

        with self.assertRaises(TypeError):
            simulate([], initial_registers=[("R1", 2)])
        with self.assertRaises(TypeError):
            simulate([], initial_memory=[(1, 2)])

    def test_forwarding_flag_must_be_boolean(self):
        with self.assertRaises(TypeError):
            simulate([], forwarding=1)

    def test_hazard_time_is_reported_in_seconds(self):
        program = [
            parse_instruction("ADD R1, R2, R3"),
            parse_instruction("SUB R4, R1, R5"),
        ]
        result = simulate(
            program,
            clock_period_seconds=parse_clock_period("2"),
        )
        output = StringIO()
        with redirect_stdout(output):
            print_report(program, result)

        self.assertIn("operand wait 2 cycle(s) (4.000e-09 s)", output.getvalue())
        self.assertIn(
            "Total pipeline time spent stalled on data hazards: "
            "2 cycle(s) (4.000e-09 s).",
            output.getvalue(),
        )
        self.assertIn("Clock period:     2.000e-09 s/cycle", output.getvalue())

    def test_report_formats_integers_beyond_decimal_conversion_limit(self):
        get_limit = getattr(sys, "get_int_max_str_digits", None)
        if get_limit is None or not 0 < get_limit() <= 10000:
            self.skipTest("Python decimal integer conversion limit is not enabled")
        value = 1 << (get_limit() * 4)
        address = value + 1
        program = [
            parse_instruction(f"LOAD R2, {hex(address)}"),
            parse_instruction("ADD R3, R2, R2"),
            parse_instruction(f"STORE R1, {hex(address)}"),
        ]
        registers = parse_initial_registers(f"R1=-{hex(value)}")
        result = simulate(program, registers, {address: value})

        for summary in (False, True):
            with self.subTest(summary=summary):
                output = StringIO()
                with redirect_stdout(output):
                    print_report(program, result, summary=summary)
                self.assertIn(f"R1=-{hex(value)}", output.getvalue())
                self.assertIn(f"R3={hex(value * 2)}", output.getvalue())
                self.assertIn(f"[{hex(address)}] = -{hex(value)}", output.getvalue())
                if not summary:
                    self.assertIn(f"LOAD R2, {hex(address)}", output.getvalue())
                    self.assertIn(f"STORE R1, {hex(address)}", output.getvalue())

        with self.assertRaisesRegex(ValueError, "must be an integer") as caught:
            simulate([], initial_memory={address: 1.5})
        self.assertIn(hex(address), str(caught.exception))

    def test_clock_period_defaults_to_one_nanosecond_and_must_be_positive(self):
        self.assertEqual(parse_clock_period(""), 1e-9)
        self.assertEqual(parse_clock_period("0.5"), 0.5e-9)
        with self.assertRaises(ValueError):
            parse_clock_period("0")
        with self.assertRaises(ValueError):
            parse_clock_period("nan")

    def test_clock_period_rejects_integers_too_large_for_float(self):
        with self.assertRaisesRegex(
            ValueError, "clock_period_seconds must be a positive finite number"
        ):
            simulate([], clock_period_seconds=10**10000)

    def test_large_clock_period_produces_finite_stall_times_in_reports(self):
        program = [
            parse_instruction("ADD R1, R0, R0"),
            parse_instruction("ADD R2, R1, R0"),
        ]
        normal = simulate(program, clock_period_seconds=1e308)
        forwarded = simulate(program, clock_period_seconds=1e308, forwarding=True)
        output = StringIO()
        with redirect_stdout(output):
            print_report(program, normal)
            print_comparison(normal, forwarded)
        self.assertIn("operand wait 2 cycle(s) (2.000e+308 s)", output.getvalue())
        self.assertIn("Cycles saved: 2 (2.000e+308 s)", output.getvalue())
        self.assertNotIn("inf", output.getvalue())

    def test_empty_program_speedup_is_undefined(self):
        self.assertIsNone(simulate([]).speedup)
        self.assertEqual(simulate([parse_instruction("LOAD R1, 0")]).speedup, 1.0)

    def test_summary_cli_omits_timeline_and_individual_hazards(self):
        completed = subprocess.run(
            [sys.executable, "-m", "pipeline_simulator", "--summary"],
            input="1\nR2=6 R3=2\n\nADD R1 R2 R3\nADD R4 R1 R0\nDONE\n",
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertIn("DATA DEPENDENCY SUMMARY", completed.stdout)
        self.assertIn("Dependencies:     1", completed.stdout)
        self.assertIn("FORWARDING COMPARISON", completed.stdout)
        self.assertNotIn("PIPELINE TIMELINE", completed.stdout)
        self.assertNotIn("I2 reads R1", completed.stdout)

    def test_tiny_clock_period_is_rejected_and_prompt_retries(self):
        with self.assertRaisesRegex(ValueError, "too small"):
            parse_clock_period("1e-320")

        output = StringIO()
        with patch("builtins.input", side_effect=["1e-320", "1", "", "", "DONE"]):
            with redirect_stdout(output):
                main()
        self.assertIn("Input error: Clock period is too small", output.getvalue())
        self.assertIn("Clock period:     1.000e-09 s/cycle", output.getvalue())

    def test_report_distinguishes_dependencies_from_stalls(self):
        program = [
            parse_instruction("ADD R1, R2, R3"),
            parse_instruction("ADD R4, R0, R0"),
            parse_instruction("ADD R5, R0, R0"),
            parse_instruction("ADD R6, R0, R0"),
            parse_instruction("SUB R7, R1, R0"),
        ]
        output = StringIO()
        with redirect_stdout(output):
            print_report(program, simulate(program))

        self.assertIn("DATA DEPENDENCIES AND STALLS", output.getvalue())
        self.assertIn("I5 reads R1 from I1: operand wait 0 cycle(s)", output.getvalue())
        self.assertIn("A dependency may require no stall", output.getvalue())

    def test_forwarding_eliminates_arithmetic_stalls(self):
        program = [
            parse_instruction("ADD R1, R2, R3"),
            parse_instruction("SUB R4, R1, R5"),
        ]
        registers = {"R2": 6, "R3": 2, "R5": 3}
        normal = simulate(program, registers)
        forwarded = simulate(program, registers, forwarding=True)

        self.assertEqual(normal.pipeline_cycles, 8)
        self.assertEqual(forwarded.pipeline_cycles, 6)
        self.assertEqual(forwarded.data_hazard_stall_cycles, 0)
        self.assertEqual(forwarded.timeline[1][3], "ID")
        self.assertEqual(forwarded.timeline[1][4], "EX")
        self.assertEqual(forwarded.registers, normal.registers)
        self.assertEqual(forwarded.registers["R4"], 5)

    def test_forwarding_load_use_and_store_data(self):
        program = [
            parse_instruction("LOAD R1, 12"),
            parse_instruction("ADD R2, R1, R1"),
            parse_instruction("STORE R2, 16"),
            parse_instruction("LOAD R3, 16"),
        ]
        normal = simulate(program, initial_memory={12: 27})
        forwarded = simulate(program, initial_memory={12: 27}, forwarding=True)

        self.assertEqual(forwarded.data_hazard_stall_cycles, 1)
        self.assertEqual(forwarded.pipeline_cycles, 9)
        self.assertEqual(forwarded.registers, normal.registers)
        self.assertEqual(forwarded.memory, normal.memory)
        self.assertEqual(forwarded.registers["R3"], 54)

    def test_forwarding_uses_latest_producer_and_separate_operands(self):
        program = [
            parse_instruction("ADD R1, R2, R3"),
            parse_instruction("ADD R1, R1, R2"),
            parse_instruction("SUB R4, R1, R2"),
            parse_instruction("STORE R4, 20"),
        ]
        normal = simulate(program, initial_registers={"R2": 6, "R3": 2})
        forwarded = simulate(
            program, initial_registers={"R2": 6, "R3": 2}, forwarding=True
        )

        self.assertEqual(forwarded.data_hazard_stall_cycles, 0)
        self.assertEqual(forwarded.registers, normal.registers)
        self.assertEqual(forwarded.memory, {20: 8})

    def test_forwarding_resolves_both_operands_from_different_producers(self):
        program = [
            parse_instruction("ADD R1, R3, R4"),
            parse_instruction("SUB R2, R3, R4"),
            parse_instruction("ADD R5, R1, R2"),
        ]
        result = simulate(
            program, initial_registers={"R3": 9, "R4": 4}, forwarding=True
        )

        self.assertEqual(result.data_hazard_stall_cycles, 0)
        self.assertEqual(result.registers["R5"], 18)

    def test_forwarding_load_to_store_needs_no_stall(self):
        program = [
            parse_instruction("LOAD R1, 12"),
            parse_instruction("STORE R1, 16"),
            parse_instruction("LOAD R2, 16"),
        ]
        baseline = simulate(program, initial_memory={12: 27})
        result = simulate(program, initial_memory={12: 27}, forwarding=True)

        self.assertEqual(baseline.data_hazard_stall_cycles, 2)
        self.assertEqual(result.data_hazard_stall_cycles, 0)
        self.assertEqual(result.pipeline_cycles, 7)
        self.assertEqual(result.timeline[1][3], "ID")
        self.assertEqual(result.timeline[1][5], "MEM")
        self.assertEqual(result.hazards[0].wait_cycles, 0)
        self.assertEqual(result.memory[16], 27)
        self.assertEqual(result.registers, baseline.registers)
        self.assertEqual(result.memory, baseline.memory)

    def test_store_forwarding_uses_latest_producer_and_preserves_older_values(self):
        program = [
            parse_instruction("ADD R1, R3, R4"),
            parse_instruction("LOAD R1, 12"),
            parse_instruction("STORE R1, 16"),
            parse_instruction("ADD R1, R3, R3"),
            parse_instruction("STORE R1, 20"),
        ]
        initial = {"R3": 3, "R4": 4}
        baseline = simulate(program, initial, {12: 27})
        result = simulate(program, initial, {12: 27}, forwarding=True)

        self.assertEqual(result.data_hazard_stall_cycles, 0)
        self.assertEqual(result.memory, {12: 27, 16: 27, 20: 6})
        self.assertEqual(result.registers, baseline.registers)
        self.assertEqual(result.memory, baseline.memory)

    def test_interactive_report_compares_both_modes(self):
        inputs = ["1", "R2=6, R3=2, R5=3", "", "ADD R1, R2, R3",
                  "SUB R4, R1, R5", "DONE"]
        output = StringIO()
        with patch("builtins.input", side_effect=inputs), redirect_stdout(output):
            main()

        report = output.getvalue()
        self.assertIn("SIMULATION RESULTS - WITHOUT FORWARDING", report)
        self.assertIn("SIMULATION RESULTS - WITH FORWARDING", report)
        self.assertIn("FORWARDING COMPARISON", report)
        self.assertIn("Cycles saved: 2 (2.000e-09 s)", report)
        self.assertIn("Pipeline speedup: 1.33x", report)

    def test_unknown_memory_addresses_read_as_zero(self):
        result = simulate([parse_instruction("LOAD R6, 100")])

        self.assertEqual(result.registers["R6"], 0)
        self.assertEqual(result.pipeline_cycles, 5)

    def test_interactive_initial_values_are_parsed_and_used(self):
        registers = parse_initial_registers("R1=12, R2=8 R5=-3")
        memory = parse_initial_memory("100=25, 0x68=7")
        result = simulate(
            [
                parse_instruction("ADD R3, R1, R2"),
                parse_instruction("SUB R4, R3, R5"),
                parse_instruction("LOAD R6, 100"),
            ],
            initial_registers=registers,
            initial_memory=memory,
        )

        self.assertEqual(result.registers["R3"], 20)
        self.assertEqual(result.registers["R4"], 23)
        self.assertEqual(result.registers["R6"], 25)
        self.assertEqual(result.memory[104], 7)


if __name__ == "__main__":
    unittest.main()
