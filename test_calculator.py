"""
Comprehensive unit, security, regression, and concurrency test suite
for the calculator engine, operations library, and layered guards.
"""

from __future__ import annotations

import json
import math
import random
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import operations as ops
from calculator import Calculator
from guards import (
    AuditLog,
    CoreGuards,
    DivisionByZeroError,
    ExpressionSecurityError,
    IntegrityCheckError,
    MarginalGuards,
    NumericalDomainError,
    RedundantGuards,
)


class TestBasicArithmetic(unittest.TestCase):
    """Тесты базовых арифметических операций и граничных случаев."""

    def test_add_sub_mul_div(self) -> None:
        self.assertAlmostEqual(ops.add(2, 3), 5.0)
        self.assertAlmostEqual(ops.add(-10.5, 4.5), -6.0)
        self.assertAlmostEqual(ops.sub(10, 3.5), 6.5)
        self.assertAlmostEqual(ops.mul(-3, -7), 21.0)
        self.assertAlmostEqual(ops.div(7, 2), 3.5)

    def test_floor_div_mod_power_neg_abs_clamp(self) -> None:
        self.assertEqual(ops.floor_div(7, 2), 3.0)
        self.assertEqual(ops.mod(10, 3), 1.0)
        self.assertAlmostEqual(ops.power(2, 10), 1024.0)
        self.assertAlmostEqual(ops.power(-2, 3), -8.0)
        self.assertEqual(ops.neg(5), -5.0)
        self.assertEqual(ops.abs_val(-42.5), 42.5)
        self.assertEqual(ops.clamp(15, 0, 10), 10.0)
        self.assertEqual(ops.clamp(-5, 0, 10), 0.0)
        self.assertEqual(ops.clamp(5, 0, 10), 5.0)

    def test_decimal_input_acceptance(self) -> None:
        self.assertAlmostEqual(ops.add(Decimal("1.25"), Decimal("2.75")), 4.0)

    def test_signed_zero_normalized(self) -> None:
        res = ops.mul(-0.0, 5.0)
        self.assertEqual(res, 0.0)
        self.assertGreater(math.copysign(1.0, res), 0)

    def test_bool_and_invalid_types_rejected(self) -> None:
        with self.assertRaises(TypeError):
            ops.add(True, 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ops.mul(2, False)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ops.div("10", 2)  # type: ignore[arg-type]

    def test_nan_and_inf_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(NumericalDomainError):
                ops.add(bad, 1.0)

    def test_clamp_invalid_bounds(self) -> None:
        with self.assertRaises(NumericalDomainError):
            ops.clamp(5, 10, 2)


class TestScientificAndTrigonometry(unittest.TestCase):
    # 测试开方、三角函数、反三角函数、双曲函数及对数函数

    def test_roots(self) -> None:
        self.assertAlmostEqual(ops.sqrt(81), 9.0)
        self.assertAlmostEqual(ops.cbrt(-27), -3.0)
        self.assertAlmostEqual(ops.nth_root(16, 4), 2.0)
        self.assertAlmostEqual(ops.nth_root(-32, 5), -2.0)

        with self.assertRaises(NumericalDomainError):
            ops.sqrt(-1)
        with self.assertRaises(NumericalDomainError):
            ops.nth_root(-16, 4)
        with self.assertRaises(DivisionByZeroError):
            ops.nth_root(0, -2)

    def test_trigonometry_rad_and_deg(self) -> None:
        self.assertAlmostEqual(ops.sin(math.pi / 2, "rad"), 1.0)
        self.assertEqual(ops.sin(math.pi, "rad"), 0.0)
        self.assertEqual(ops.cos(math.pi / 2, "rad"), 0.0)
        self.assertAlmostEqual(ops.sin(30, "deg"), 0.5)
        self.assertAlmostEqual(ops.cos(60, "deg"), 0.5)
        self.assertAlmostEqual(ops.tan(45, "deg"), 1.0)
        self.assertAlmostEqual(ops.asin(0.5, "deg"), 30.0)
        self.assertAlmostEqual(ops.acos(0.5, "deg"), 60.0)
        self.assertAlmostEqual(ops.atan(1.0, "deg"), 45.0)

        with self.assertRaises(NumericalDomainError):
            ops.tan(90, "deg")
        with self.assertRaises(NumericalDomainError):
            ops.asin(1.5)
        with self.assertRaises(NumericalDomainError):
            ops.acos(-1.1)

    def test_hyperbolic_and_logs(self) -> None:
        self.assertAlmostEqual(ops.sinh(0), 0.0)
        self.assertAlmostEqual(ops.cosh(0), 1.0)
        self.assertAlmostEqual(ops.tanh(0), 0.0)
        self.assertAlmostEqual(ops.ln(math.e), 1.0)
        self.assertAlmostEqual(ops.log10(1000), 3.0)
        self.assertAlmostEqual(ops.log2(256), 8.0)
        self.assertAlmostEqual(ops.log(81, 3), 4.0)
        self.assertAlmostEqual(ops.exp(1), math.e)

        with self.assertRaises(NumericalDomainError):
            ops.ln(0)
        with self.assertRaises(NumericalDomainError):
            ops.log(10, 1)
        with self.assertRaises(NumericalDomainError):
            ops.exp(1000)


class TestCombinatoricsAndNumberTheory(unittest.TestCase):
    def test_factorial_perm_comb(self) -> None:
        self.assertEqual(ops.factorial(0), 1)
        self.assertEqual(ops.factorial(6), 720)
        self.assertEqual(ops.permutations(5, 3), 60)
        self.assertEqual(ops.combinations(5, 3), 10)
        self.assertEqual(ops.combinations(3, 5), 0)

        with self.assertRaises(NumericalDomainError):
            ops.factorial(-1)
        with self.assertRaises(NumericalDomainError):
            ops.factorial(CoreGuards.MAX_FACTORIAL_N + 1)

    def test_gcd_lcm_primes_fibonacci(self) -> None:
        self.assertEqual(ops.gcd(48, 18), 6)
        self.assertEqual(ops.lcm(12, 18), 36)
        self.assertTrue(ops.is_prime(2))
        self.assertTrue(ops.is_prime(9973))
        self.assertFalse(ops.is_prime(1))
        self.assertFalse(ops.is_prime(100))
        self.assertEqual(ops.prime_factors(360), [2, 2, 2, 3, 3, 5])
        self.assertEqual(ops.fibonacci(0), 0)
        self.assertEqual(ops.fibonacci(10), 55)

        with self.assertRaises(NumericalDomainError):
            ops.prime_factors(1)
        with self.assertRaises(NumericalDomainError):
            ops.fibonacci(-5)


class TestStatisticsBitwiseFinanceAndLinAlg(unittest.TestCase):
    """Проверка статистических, битовых, финансовых и векторных функций."""

    def test_statistics(self) -> None:
        data = [2, 4, 4, 4, 5, 5, 7, 9]
        self.assertAlmostEqual(ops.mean(data), 5.0)
        self.assertAlmostEqual(ops.median(data), 4.5)
        self.assertAlmostEqual(ops.mode(data), 4.0)
        self.assertAlmostEqual(ops.variance(data, sample=False), 4.0)
        self.assertAlmostEqual(ops.std_dev(data, sample=False), 2.0)
        self.assertAlmostEqual(ops.percentile([10, 20, 30, 40], 50), 25.0)
        self.assertAlmostEqual(ops.percentile([10, 20, 30, 40], 0), 10.0)
        self.assertAlmostEqual(ops.percentile([10, 20, 30, 40], 100), 40.0)

        with self.assertRaises(NumericalDomainError):
            ops.mean([])
        with self.assertRaises(NumericalDomainError):
            ops.variance([42], sample=True)
        with self.assertRaises(NumericalDomainError):
            ops.percentile([1, 2], 101)

    def test_programmer_ops(self) -> None:
        self.assertEqual(ops.ProgrammerOps.bit_and(0b1100, 0b1010), 0b1000)
        self.assertEqual(ops.ProgrammerOps.bit_or(0b1100, 0b1010), 0b1110)
        self.assertEqual(ops.ProgrammerOps.bit_xor(0b1100, 0b1010), 0b0110)
        self.assertEqual(ops.ProgrammerOps.bit_not(0), -1)
        self.assertEqual(ops.ProgrammerOps.shift_left(1, 8), 256)
        self.assertEqual(ops.ProgrammerOps.shift_right(256, 4), 16)
        self.assertEqual(ops.ProgrammerOps.to_base(255, 16), "FF")
        self.assertEqual(ops.ProgrammerOps.to_base(-10, 2), "-1010")
        self.assertEqual(ops.ProgrammerOps.from_base("FF", 16), 255)

        with self.assertRaises(NumericalDomainError):
            ops.ProgrammerOps.shift_left(1, 2000)
        with self.assertRaises(NumericalDomainError):
            ops.ProgrammerOps.to_base(10, 37)

    def test_finance_and_units(self) -> None:
        self.assertAlmostEqual(ops.compound_interest(1000, 0.12, 1, 12), 1126.8250301319697)
        self.assertAlmostEqual(ops.loan_monthly_payment(12000, 0.0, 12), 1000.0)
        self.assertAlmostEqual(ops.loan_monthly_payment(100000, 0.06, 360), 599.5505251527569)
        self.assertAlmostEqual(ops.percentage_change(200, 250), 25.0)
        self.assertAlmostEqual(ops.celsius_to_fahrenheit(100), 212.0)
        self.assertAlmostEqual(ops.fahrenheit_to_celsius(32), 0.0)
        self.assertAlmostEqual(ops.celsius_to_kelvin(0), 273.15)
        self.assertAlmostEqual(ops.bmi(70, 1.75), 22.857142857142858)

        with self.assertRaises(NumericalDomainError):
            ops.celsius_to_kelvin(-300)
        with self.assertRaises(NumericalDomainError):
            ops.bmi(-70, 1.75)

    def test_linear_algebra_and_quadratic(self) -> None:
        sol2 = ops.solve_quadratic(1, -3, 2)
        self.assertEqual(sol2.roots, (1.0, 2.0))

        sol1 = ops.solve_quadratic(1, -2, 1)
        self.assertEqual(sol1.roots, (1.0,))

        sol0 = ops.solve_quadratic(1, 0, 1)
        self.assertEqual(sol0.roots, ())

        sol_lin = ops.solve_quadratic(0, 2, -8)
        self.assertEqual(sol_lin.roots, (4.0,))

        with self.assertRaises(NumericalDomainError):
            ops.solve_quadratic(0, 0, 5)

        self.assertAlmostEqual(ops.dot_product([1, 2, 3], [4, 5, 6]), 32.0)
        self.assertAlmostEqual(ops.vector_norm([3, 4]), 5.0)
        self.assertAlmostEqual(ops.vector_norm([3, -4], p=1), 7.0)
        self.assertEqual(
            ops.matrix_multiply_2x2(((1, 2), (3, 4)), ((5, 6), (7, 8))),
            ((19.0, 22.0), (43.0, 50.0)),
        )


class TestExpressionEvaluatorAndState(unittest.TestCase):
    def setUp(self) -> None:
        self.calc = Calculator(angle_mode="rad")

    def test_complex_expressions(self) -> None:
        self.assertAlmostEqual(self.calc.evaluate("2 + 3 * 4"), 14.0)
        self.assertAlmostEqual(self.calc.evaluate("(2 + 3) * 4"), 20.0)
        self.assertAlmostEqual(self.calc.evaluate("sin(pi / 2) + sqrt(16) + fact(4)"), 29.0)
        self.assertAlmostEqual(self.calc.evaluate("log(81, 3) + gcd(24, 36) + fib(7)"), 29.0)
        self.assertAlmostEqual(self.calc.evaluate("hypot(3, 4) * 2"), 10.0)

    def test_angle_mode_switch(self) -> None:
        self.calc.angle_mode = "deg"
        self.assertAlmostEqual(self.calc.evaluate("sin(90) + cos(0)"), 2.0)
        self.calc.angle_mode = "rad"
        self.assertAlmostEqual(self.calc.evaluate("cos(pi)"), -1.0)

    def test_variables_and_ans_and_memory(self) -> None:
        self.assertAlmostEqual(self.calc.evaluate("x = 10"), 10.0)
        self.assertAlmostEqual(self.calc.evaluate("y = x * 2 + 5"), 25.0)
        self.assertAlmostEqual(self.calc.evaluate("ans + x"), 35.0)

        self.calc.memory.memory_add(100)
        self.calc.memory.memory_sub(30)
        self.assertAlmostEqual(self.calc.evaluate("mem / 7"), 10.0)
        self.calc.memory.memory_clear()
        self.assertEqual(self.calc.memory.memory_recall(), 0.0)

    def test_cannot_overwrite_reserved_names(self) -> None:
        for reserved in ("pi", "sin", "ans", "mem"):
            with self.assertRaises(ExpressionSecurityError):
                self.calc.evaluate(f"{reserved} = 5")

    def test_history_undo_redo_and_json_export(self) -> None:
        self.calc.evaluate("1 + 1")
        self.calc.evaluate("2 + 2")
        self.assertEqual(len(self.calc.history.entries), 2)
        self.assertEqual(self.calc.last_result, 4.0)

        undone = self.calc.undo()
        self.assertIsNotNone(undone)
        self.assertEqual(self.calc.last_result, 2.0)

        redone = self.calc.redo()
        self.assertIsNotNone(redone)
        self.assertEqual(self.calc.last_result, 4.0)

        exported = json.loads(self.calc.history.export_json())
        self.assertEqual(len(exported), 2)
        self.assertEqual(exported[0]["expression"], "1 + 1")


class TestLayeredGuardsSecurity(unittest.TestCase):
    # 测试三层防护体系：核心安全校验、边界辅助校验、冗余校验

    def setUp(self) -> None:
        self.calc = Calculator()

    def test_essential_division_by_zero_and_power_dos(self) -> None:
        with self.assertRaises(DivisionByZeroError):
            self.calc.evaluate("10 / (5 - 5)")
        with self.assertRaises(DivisionByZeroError):
            self.calc.evaluate("0 ** -2")
        with self.assertRaises(NumericalDomainError):
            self.calc.evaluate("9 ** 9 ** 9")
        with self.assertRaises(NumericalDomainError):
            self.calc.evaluate("2 ** 50000")

    def test_essential_ast_injection_blocked(self) -> None:
        payloads = [
            "__import__('os').system('echo pwned')",
            "open('secret.txt').read()",
            "(lambda x: x)(5)",
            "[x for x in range(10)]",
            "().__class__.__bases__[0]",
            "eval('1+1')",
            "exec('x=1')",
            "pi.__class__",
            "1 + '2'",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ExpressionSecurityError):
                    self.calc.evaluate(payload)

    def test_essential_ast_depth_and_node_limits(self) -> None:
        deep_expr = "1" + "+ (1" * 50 + ")" * 50
        with self.assertRaises(ExpressionSecurityError):
            self.calc.evaluate(deep_expr)

        wide_expr = " + ".join(["1"] * 300)
        with self.assertRaises(ExpressionSecurityError):
            self.calc.evaluate(wide_expr)

    def test_marginal_unicode_sanitization_and_length_limit(self) -> None:
        # Полноширинные символы и невидимый пробел zero-width space
        result = self.calc.evaluate("\ufeff\u200b２＋３＊４")
        self.assertAlmostEqual(result, 14.0)
        self.assertTrue(
            any(r.guard_name == "UnicodeSanitizer" for r in self.calc.audit.records)
        )

        too_long = "1+" * (MarginalGuards.MAX_EXPRESSION_LENGTH // 2 + 5) + "1"
        with self.assertRaises(ExpressionSecurityError):
            self.calc.evaluate(too_long)

    def test_marginal_float_decimal_drift_logged(self) -> None:
        self.calc.audit.clear()
        self.calc.evaluate("0.1 + 0.2")
        # 0.1 + 0.2 = 0.30000000000000004 -> drift ~ 4e-17 (< 1e-12)
        # Принудительно проверим детектор на более заметной погрешности
        audit = AuditLog()
        MarginalGuards.monitor_decimal_drift(1e16, 1.0, "+", 1e16, audit=audit)
        self.assertTrue(any(r.guard_name == "DecimalDriftMonitor" for r in audit.records))

    def test_redundant_guards_behavior(self) -> None:
        audit = AuditLog()
        self.assertTrue(RedundantGuards.verify_runtime_invariants(audit=audit))
        self.assertTrue(any(r.guard_name == "RuntimeInvariantCheck" for r in audit.records))

        # Имитация недетерминированного сбоя для проверки RedundantExecutionGuard
        counter = {"n": 0}

        def flaky() -> int:
            counter["n"] += 1
            return counter["n"]

        with self.assertRaises(IntegrityCheckError):
            RedundantGuards.execute_with_redundant_verification(flaky, audit=audit)


class TestPropertyAndConcurrencyStress(unittest.TestCase):
    """Стресс-тесты математических инвариантов и многопоточной работы."""

    def test_randomized_algebraic_identities(self) -> None:
        rng = random.Random(2026)
        calc = Calculator()
        for _ in range(100):
            a = rng.uniform(-500.0, 500.0)
            b = rng.uniform(-500.0, 500.0)
            self.assertAlmostEqual(calc.add(a, b), calc.add(b, a), places=9)
            self.assertAlmostEqual(calc.mul(a, b), calc.mul(b, a), places=9)
            self.assertAlmostEqual(calc.sub(calc.add(a, b), b), a, places=7)
            if abs(b) > 1e-3:
                self.assertAlmostEqual(calc.mul(calc.div(a, b), b), a, places=7)

    def test_multithreaded_evaluation_safety(self) -> None:
        errors: list[Exception] = []

        def worker(idx: int) -> float:
            local_calc = Calculator()
            return local_calc.evaluate(f"sqrt({idx * idx}) + ({idx} * 2) - {idx}")

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(worker, i) for i in range(1, 65)]
            for idx, fut in enumerate(futures, start=1):
                try:
                    self.assertAlmostEqual(fut.result(), float(idx * 2))
                except Exception as exc:
                    errors.append(exc)

        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
