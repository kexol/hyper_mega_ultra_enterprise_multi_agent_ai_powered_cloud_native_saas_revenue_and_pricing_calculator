"""
Mathematical operations library covering arithmetic, scientific functions,
number theory, statistics, bitwise operations, finance, unit conversions,
and elementary linear algebra.
"""

from __future__ import annotations

import functools
import math
import statistics
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

from guards import (
    AuditLog,
    CoreGuards,
    DivisionByZeroError,
    MarginalGuards,
    NumericalDomainError,
    RedundantGuards,
)

# =============================================================================
# Математические константы
# =============================================================================

CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "phi": (1.0 + math.sqrt(5.0)) / 2.0,
    "sqrt2": math.sqrt(2.0),
    "ln2": math.log(2.0),
    "ln10": math.log(10.0),
}


# =============================================================================
# Strategy-based Binary Operations
# =============================================================================


class BinaryOperationStrategy(ABC):
    """Abstract base class for validated binary arithmetic operations."""

    symbol: str = ""

    @abstractmethod
    def compute(self, a: float, b: float, audit: AuditLog | None = None) -> float:
        """Execute the binary operation on two finite real operands."""


class AddStrategy(BinaryOperationStrategy):
    symbol = "+"

    def compute(self, a: float, b: float, audit: AuditLog | None = None) -> float:
        x = CoreGuards.ensure_real_number(a, "a")
        y = CoreGuards.ensure_real_number(b, "b")
        result = RedundantGuards.verify_commutativity(x, y, lambda u, v: u + v, audit=audit)
        result = CoreGuards.ensure_finite_result(result, "add")
        MarginalGuards.monitor_decimal_drift(x, y, "+", result, audit=audit)
        return MarginalGuards.normalize_signed_zero(result, audit=audit)


class SubtractStrategy(BinaryOperationStrategy):
    symbol = "-"

    def compute(self, a: float, b: float, audit: AuditLog | None = None) -> float:
        # 执行减法前先校验输入范围并检查浮点精度偏移
        x = CoreGuards.ensure_real_number(a, "a")
        y = CoreGuards.ensure_real_number(b, "b")
        result = RedundantGuards.execute_with_redundant_verification(
            lambda u, v: u - v, x, y, audit=audit
        )
        result = CoreGuards.ensure_finite_result(result, "sub")
        MarginalGuards.monitor_decimal_drift(x, y, "-", result, audit=audit)
        return MarginalGuards.normalize_signed_zero(result, audit=audit)


class MultiplyStrategy(BinaryOperationStrategy):
    symbol = "*"

    def compute(self, a: float, b: float, audit: AuditLog | None = None) -> float:
        """Умножение с проверкой коммутативности и нормализацией отрицательного нуля."""
        x = CoreGuards.ensure_real_number(a, "a")
        y = CoreGuards.ensure_real_number(b, "b")
        result = RedundantGuards.verify_commutativity(x, y, lambda u, v: u * v, audit=audit)
        result = CoreGuards.ensure_finite_result(result, "mul")
        MarginalGuards.monitor_decimal_drift(x, y, "*", result, audit=audit)
        return MarginalGuards.normalize_signed_zero(result, audit=audit)


class DivideStrategy(BinaryOperationStrategy):
    symbol = "/"

    def compute(self, a: float, b: float, audit: AuditLog | None = None) -> float:
        x = CoreGuards.ensure_real_number(a, "a")
        y = CoreGuards.ensure_real_number(b, "b")
        CoreGuards.check_divisor(y)
        result = RedundantGuards.execute_with_redundant_verification(
            lambda u, v: u / v, x, y, audit=audit
        )
        result = CoreGuards.ensure_finite_result(result, "div")
        MarginalGuards.monitor_decimal_drift(x, y, "/", result, audit=audit)
        return MarginalGuards.normalize_signed_zero(result, audit=audit)


class FloorDivideStrategy(BinaryOperationStrategy):
    symbol = "//"

    def compute(self, a: float, b: float, audit: AuditLog | None = None) -> float:
        x = CoreGuards.ensure_real_number(a, "a")
        y = CoreGuards.ensure_real_number(b, "b")
        CoreGuards.check_divisor(y)
        result = float(x // y)
        return MarginalGuards.normalize_signed_zero(
            CoreGuards.ensure_finite_result(result, "floor_div"), audit=audit
        )


class ModuloStrategy(BinaryOperationStrategy):
    symbol = "%"

    def compute(self, a: float, b: float, audit: AuditLog | None = None) -> float:
        # 校验除数不为零后再计算取模结果
        x = CoreGuards.ensure_real_number(a, "a")
        y = CoreGuards.ensure_real_number(b, "b")
        CoreGuards.check_divisor(y)
        result = float(x % y)
        return MarginalGuards.normalize_signed_zero(
            CoreGuards.ensure_finite_result(result, "mod"), audit=audit
        )


class PowerStrategy(BinaryOperationStrategy):
    symbol = "**"

    def compute(self, a: float, b: float, audit: AuditLog | None = None) -> float:
        x = CoreGuards.ensure_real_number(a, "base")
        y = CoreGuards.ensure_real_number(b, "exponent")
        CoreGuards.check_power_bounds(x, y)
        result = float(math.pow(x, y))
        return MarginalGuards.normalize_signed_zero(
            CoreGuards.ensure_finite_result(result, "power"), audit=audit
        )


# =============================================================================
# Базовая арифметика (функциональный интерфейс)
# =============================================================================

_ADD = AddStrategy()
_SUB = SubtractStrategy()
_MUL = MultiplyStrategy()
_DIV = DivideStrategy()
_FLOORDIV = FloorDivideStrategy()
_MOD = ModuloStrategy()
_POW = PowerStrategy()


def add(a: float, b: float, audit: AuditLog | None = None) -> float:
    return _ADD.compute(a, b, audit=audit)


def sub(a: float, b: float, audit: AuditLog | None = None) -> float:
    return _SUB.compute(a, b, audit=audit)


def mul(a: float, b: float, audit: AuditLog | None = None) -> float:
    return _MUL.compute(a, b, audit=audit)


def div(a: float, b: float, audit: AuditLog | None = None) -> float:
    return _DIV.compute(a, b, audit=audit)


def floor_div(a: float, b: float, audit: AuditLog | None = None) -> float:
    return _FLOORDIV.compute(a, b, audit=audit)


def mod(a: float, b: float, audit: AuditLog | None = None) -> float:
    return _MOD.compute(a, b, audit=audit)


def power(a: float, b: float, audit: AuditLog | None = None) -> float:
    return _POW.compute(a, b, audit=audit)


def neg(a: float) -> float:
    x = CoreGuards.ensure_real_number(a, "a")
    return MarginalGuards.normalize_signed_zero(-x)


def abs_val(a: float) -> float:
    return abs(CoreGuards.ensure_real_number(a, "a"))


def clamp(value: float, low: float, high: float) -> float:
    """Ограничивает значение диапазоном [low, high]."""
    v = CoreGuards.ensure_real_number(value, "value")
    lo = CoreGuards.ensure_real_number(low, "low")
    hi = CoreGuards.ensure_real_number(high, "high")
    if lo > hi:
        raise NumericalDomainError(f"Lower bound ({lo}) cannot exceed upper bound ({hi}).")
    return max(lo, min(v, hi))


# =============================================================================
# 科学计算与三角函数
# =============================================================================


def sqrt(x: float) -> float:
    val = CoreGuards.ensure_real_number(x, "x")
    if val < 0.0:
        raise NumericalDomainError("Square root is undefined for negative real numbers.")
    return math.sqrt(val)


def cbrt(x: float) -> float:
    # 兼容负数立方根的实数域计算
    val = CoreGuards.ensure_real_number(x, "x")
    return math.cbrt(val)


def nth_root(x: float, n: float) -> float:
    """Вычисляет корень n-й степени из числа x в вещественной области."""
    val = CoreGuards.ensure_real_number(x, "x")
    degree = CoreGuards.ensure_real_number(n, "n")
    CoreGuards.check_divisor(degree)
    if val < 0.0:
        if degree.is_integer() and int(degree) % 2 != 0:
            return -math.pow(abs(val), 1.0 / degree)
        raise NumericalDomainError("Even or fractional root of a negative number is not real.")
    if val == 0.0 and degree < 0.0:
        raise DivisionByZeroError("Negative root of zero is undefined.")
    return CoreGuards.ensure_finite_result(math.pow(val, 1.0 / degree), "nth_root")


def deg_to_rad(degrees: float) -> float:
    return math.radians(CoreGuards.ensure_real_number(degrees, "degrees"))


def rad_to_deg(radians: float) -> float:
    return math.degrees(CoreGuards.ensure_real_number(radians, "radians"))


def _to_radians_if_needed(angle: float, angle_mode: str) -> float:
    val = CoreGuards.ensure_real_number(angle, "angle")
    if angle_mode == "deg":
        return math.radians(val)
    if angle_mode == "rad":
        return val
    raise ValueError(f"Unsupported angle mode: '{angle_mode}'. Expected 'rad' or 'deg'.")


def sin(angle: float, angle_mode: str = "rad") -> float:
    rad = _to_radians_if_needed(angle, angle_mode)
    res = math.sin(rad)
    # 修正 sin(pi) 等常见极小浮点残差
    return 0.0 if abs(res) < 1e-15 else res


def cos(angle: float, angle_mode: str = "rad") -> float:
    rad = _to_radians_if_needed(angle, angle_mode)
    res = math.cos(rad)
    return 0.0 if abs(res) < 1e-15 else res


def tan(angle: float, angle_mode: str = "rad") -> float:
    rad = _to_radians_if_needed(angle, angle_mode)
    if abs(math.cos(rad)) < 1e-15:
        raise NumericalDomainError("Tangent is undefined at odd multiples of pi/2 (90 degrees).")
    res = math.tan(rad)
    return 0.0 if abs(res) < 1e-15 else CoreGuards.ensure_finite_result(res, "tan")


def asin(x: float, angle_mode: str = "rad") -> float:
    val = CoreGuards.ensure_real_number(x, "x")
    if val < -1.0 or val > 1.0:
        raise NumericalDomainError("asin domain is [-1, 1].")
    res = math.asin(val)
    return math.degrees(res) if angle_mode == "deg" else res


def acos(x: float, angle_mode: str = "rad") -> float:
    val = CoreGuards.ensure_real_number(x, "x")
    if val < -1.0 or val > 1.0:
        raise NumericalDomainError("acos domain is [-1, 1].")
    res = math.acos(val)
    return math.degrees(res) if angle_mode == "deg" else res


def atan(x: float, angle_mode: str = "rad") -> float:
    val = CoreGuards.ensure_real_number(x, "x")
    res = math.atan(val)
    return math.degrees(res) if angle_mode == "deg" else res


def sinh(x: float) -> float:
    val = CoreGuards.ensure_real_number(x, "x")
    if abs(val) > 709.0:
        raise NumericalDomainError("sinh input exceeds float64 overflow threshold.")
    return math.sinh(val)


def cosh(x: float) -> float:
    val = CoreGuards.ensure_real_number(x, "x")
    if abs(val) > 709.0:
        raise NumericalDomainError("cosh input exceeds float64 overflow threshold.")
    return math.cosh(val)


def tanh(x: float) -> float:
    return math.tanh(CoreGuards.ensure_real_number(x, "x"))


def ln(x: float) -> float:
    """Натуральный логарифм по основанию e."""
    val = CoreGuards.ensure_real_number(x, "x")
    if val <= 0.0:
        raise NumericalDomainError("Logarithm is only defined for strictly positive numbers.")
    return math.log(val)


def log10(x: float) -> float:
    val = CoreGuards.ensure_real_number(x, "x")
    if val <= 0.0:
        raise NumericalDomainError("log10 is only defined for strictly positive numbers.")
    return math.log10(val)


def log2(x: float) -> float:
    val = CoreGuards.ensure_real_number(x, "x")
    if val <= 0.0:
        raise NumericalDomainError("log2 is only defined for strictly positive numbers.")
    return math.log2(val)


def log(x: float, base: float = math.e) -> float:
    # 计算任意合法底数的对数，排除底数 <= 0 或底数等于 1 的情况
    val = CoreGuards.ensure_real_number(x, "x")
    b = CoreGuards.ensure_real_number(base, "base")
    if val <= 0.0:
        raise NumericalDomainError("Logarithm argument must be strictly positive.")
    if b <= 0.0 or b == 1.0:
        raise NumericalDomainError("Logarithm base must be strictly positive and not equal to 1.")
    return math.log(val, b)


def exp(x: float) -> float:
    val = CoreGuards.ensure_real_number(x, "x")
    if val > 709.0:
        raise NumericalDomainError("exp input exceeds float64 overflow threshold.")
    return math.exp(val)


# =============================================================================
# Combinatorics and Number Theory
# =============================================================================


def factorial(n: int) -> int:
    """Compute n! with upper bound protection against excessive memory allocation."""
    k = CoreGuards.ensure_integer(n, "n")
    if k < 0:
        raise NumericalDomainError("Factorial is undefined for negative integers.")
    if k > CoreGuards.MAX_FACTORIAL_N:
        raise NumericalDomainError(
            f"Factorial argument {k} exceeds safety cap ({CoreGuards.MAX_FACTORIAL_N})."
        )
    return math.factorial(k)


def permutations(n: int, k: int) -> int:
    """Вычисляет число размещений P(n, k) = n! / (n - k)!."""
    nv = CoreGuards.ensure_integer(n, "n")
    kv = CoreGuards.ensure_integer(k, "k")
    if nv < 0 or kv < 0:
        raise NumericalDomainError("n and k must be non-negative integers.")
    if kv > nv:
        return 0
    if nv > CoreGuards.MAX_FACTORIAL_N:
        raise NumericalDomainError(f"n exceeds safety cap ({CoreGuards.MAX_FACTORIAL_N}).")
    return math.perm(nv, kv)


def combinations(n: int, k: int) -> int:
    # 计算组合数 C(n, k)
    nv = CoreGuards.ensure_integer(n, "n")
    kv = CoreGuards.ensure_integer(k, "k")
    if nv < 0 or kv < 0:
        raise NumericalDomainError("n and k must be non-negative integers.")
    if kv > nv:
        return 0
    if nv > CoreGuards.MAX_FACTORIAL_N:
        raise NumericalDomainError(f"n exceeds safety cap ({CoreGuards.MAX_FACTORIAL_N}).")
    return math.comb(nv, kv)


def gcd(a: int, b: int) -> int:
    return math.gcd(CoreGuards.ensure_integer(a, "a"), CoreGuards.ensure_integer(b, "b"))


def lcm(a: int, b: int) -> int:
    return math.lcm(CoreGuards.ensure_integer(a, "a"), CoreGuards.ensure_integer(b, "b"))


@functools.lru_cache(maxsize=4096)
def is_prime(n: int) -> bool:
    """Deterministic trial division primality check using 6k +/- 1 wheel."""
    k = CoreGuards.ensure_integer(n, "n")
    if k < 2:
        return False
    if k in (2, 3):
        return True
    if k % 2 == 0 or k % 3 == 0:
        return False
    i = 5
    while i * i <= k:
        if k % i == 0 or k % (i + 2) == 0:
            return False
        i += 6
    return True


def prime_factors(n: int) -> list[int]:
    """Разложение положительного целого числа >= 2 на простые множители."""
    k = CoreGuards.ensure_integer(n, "n")
    if k < 2:
        raise NumericalDomainError("Prime factorization requires an integer >= 2.")
    factors: list[int] = []
    divisor = 2
    while divisor * divisor <= k:
        while k % divisor == 0:
            factors.append(divisor)
            k //= divisor
        divisor = 3 if divisor == 2 else divisor + 2
    if k > 1:
        factors.append(k)
    return factors


@functools.lru_cache(maxsize=2048)
def fibonacci(n: int) -> int:
    # 使用迭代法计算斐波那契数列第 n 项，避免递归栈溢出
    k = CoreGuards.ensure_integer(n, "n")
    if k < 0:
        raise NumericalDomainError("Fibonacci index must be non-negative.")
    if k > CoreGuards.MAX_FIBONACCI_N:
        raise NumericalDomainError(
            f"Fibonacci index {k} exceeds safety cap ({CoreGuards.MAX_FIBONACCI_N})."
        )
    a, b = 0, 1
    for _ in range(k):
        a, b = b, a + b
    return a


# =============================================================================
# Статистические функции
# =============================================================================


def _validate_series(values: Sequence[float]) -> list[float]:
    if not isinstance(values, (list, tuple)):
        raise TypeError("Data series must be a list or tuple of numbers.")
    if len(values) == 0:
        raise NumericalDomainError("Data series cannot be empty.")
    return [CoreGuards.ensure_real_number(v, f"values[{idx}]") for idx, v in enumerate(values)]


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(_validate_series(values))


def median(values: Sequence[float]) -> float:
    return float(statistics.median(_validate_series(values)))


def mode(values: Sequence[float]) -> float:
    return float(statistics.mode(_validate_series(values)))


def variance(values: Sequence[float], sample: bool = True) -> float:
    """Вычисляет выборочную (sample=True) или генеральную дисперсию."""
    data = _validate_series(values)
    if sample and len(data) < 2:
        raise NumericalDomainError("Sample variance requires at least two data points.")
    return statistics.variance(data) if sample else statistics.pvariance(data)


def std_dev(values: Sequence[float], sample: bool = True) -> float:
    return math.sqrt(variance(values, sample=sample))


def percentile(values: Sequence[float], p: float) -> float:
    # 线性插值计算第 p 百分位数 (0 <= p <= 100)
    data = sorted(_validate_series(values))
    pct = CoreGuards.ensure_real_number(p, "p")
    if pct < 0.0 or pct > 100.0:
        raise NumericalDomainError("Percentile p must be in [0, 100].")
    if len(data) == 1:
        return data[0]
    rank = (pct / 100.0) * (len(data) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return data[int(rank)]
    weight = rank - lower
    return data[lower] * (1.0 - weight) + data[upper] * weight


# =============================================================================
# Bitwise and Radix Conversions
# =============================================================================


class ProgrammerOps:
    """Bitwise arithmetic and radix conversion helpers."""

    @staticmethod
    def bit_and(a: int, b: int) -> int:
        return CoreGuards.ensure_integer(a, "a") & CoreGuards.ensure_integer(b, "b")

    @staticmethod
    def bit_or(a: int, b: int) -> int:
        return CoreGuards.ensure_integer(a, "a") | CoreGuards.ensure_integer(b, "b")

    @staticmethod
    def bit_xor(a: int, b: int) -> int:
        return CoreGuards.ensure_integer(a, "a") ^ CoreGuards.ensure_integer(b, "b")

    @staticmethod
    def bit_not(a: int) -> int:
        return ~CoreGuards.ensure_integer(a, "a")

    @staticmethod
    def shift_left(a: int, bits: int) -> int:
        av = CoreGuards.ensure_integer(a, "a")
        bv = CoreGuards.ensure_integer(bits, "bits")
        if bv < 0 or bv > 1024:
            raise NumericalDomainError("Bit shift count must be between 0 and 1024.")
        return av << bv

    @staticmethod
    def shift_right(a: int, bits: int) -> int:
        av = CoreGuards.ensure_integer(a, "a")
        bv = CoreGuards.ensure_integer(bits, "bits")
        if bv < 0 or bv > 1024:
            raise NumericalDomainError("Bit shift count must be between 0 and 1024.")
        return av >> bv

    @staticmethod
    def to_base(n: int, base: int) -> str:
        """Переводит целое число в систему счисления с основанием от 2 до 36."""
        num = CoreGuards.ensure_integer(n, "n")
        radix = CoreGuards.ensure_integer(base, "base")
        if radix < 2 or radix > 36:
            raise NumericalDomainError("Base must be between 2 and 36.")
        if num == 0:
            return "0"
        digits = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        sign = "-" if num < 0 else ""
        num = abs(num)
        out: list[str] = []
        while num > 0:
            num, rem = divmod(num, radix)
            out.append(digits[rem])
        return sign + "".join(reversed(out))

    @staticmethod
    def from_base(text: str, base: int) -> int:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text must be a non-empty string.")
        radix = CoreGuards.ensure_integer(base, "base")
        if radix < 2 or radix > 36:
            raise NumericalDomainError("Base must be between 2 and 36.")
        return int(text.strip(), radix)


# =============================================================================
# 金融计算与常用单位换算
# =============================================================================


def compound_interest(
    principal: float, annual_rate: float, years: float, compounds_per_year: int = 12
) -> float:
    # 复利终值公式：A = P * (1 + r / n) ** (n * t)
    p = CoreGuards.ensure_real_number(principal, "principal")
    r = CoreGuards.ensure_real_number(annual_rate, "annual_rate")
    t = CoreGuards.ensure_real_number(years, "years")
    n = CoreGuards.ensure_integer(compounds_per_year, "compounds_per_year")
    if p < 0.0 or t < 0.0 or n <= 0:
        raise NumericalDomainError("Principal and years must be >= 0; compounds_per_year must be > 0.")
    rate_factor = 1.0 + (r / n)
    if rate_factor < 0.0:
        raise NumericalDomainError("Effective periodic rate factor cannot be negative.")
    exponent = n * t
    CoreGuards.check_power_bounds(rate_factor, exponent)
    return CoreGuards.ensure_finite_result(p * math.pow(rate_factor, exponent), "compound_interest")


def loan_monthly_payment(principal: float, annual_rate: float, months: int) -> float:
    """Расчёт ежемесячного аннуитетного платежа по кредиту."""
    p = CoreGuards.ensure_real_number(principal, "principal")
    r = CoreGuards.ensure_real_number(annual_rate, "annual_rate")
    m = CoreGuards.ensure_integer(months, "months")
    if p < 0.0 or r < 0.0 or m <= 0:
        raise NumericalDomainError("Principal >= 0, annual_rate >= 0, and months > 0 are required.")
    if r == 0.0:
        return p / m
    monthly_rate = r / 12.0
    factor = math.pow(1.0 + monthly_rate, m)
    return CoreGuards.ensure_finite_result(
        p * (monthly_rate * factor) / (factor - 1.0), "loan_monthly_payment"
    )


def percentage_change(old_value: float, new_value: float) -> float:
    old_v = CoreGuards.ensure_real_number(old_value, "old_value")
    new_v = CoreGuards.ensure_real_number(new_value, "new_value")
    CoreGuards.check_divisor(old_v)
    return ((new_v - old_v) / abs(old_v)) * 100.0


def celsius_to_fahrenheit(c: float) -> float:
    return CoreGuards.ensure_real_number(c, "c") * 9.0 / 5.0 + 32.0


def fahrenheit_to_celsius(f: float) -> float:
    return (CoreGuards.ensure_real_number(f, "f") - 32.0) * 5.0 / 9.0


def celsius_to_kelvin(c: float) -> float:
    val = CoreGuards.ensure_real_number(c, "c")
    if val < -273.15:
        raise NumericalDomainError("Temperature cannot be below absolute zero (-273.15 C).")
    return val + 273.15


def bmi(weight_kg: float, height_m: float) -> float:
    w = CoreGuards.ensure_real_number(weight_kg, "weight_kg")
    h = CoreGuards.ensure_real_number(height_m, "height_m")
    if w <= 0.0 or h <= 0.0:
        raise NumericalDomainError("Weight and height must be strictly positive.")
    return w / (h * h)


# =============================================================================
# Linear Algebra and Polynomial Solvers
# =============================================================================


@dataclass(frozen=True)
class QuadraticSolution:
    discriminant: float
    roots: tuple[float, ...]


def solve_quadratic(a: float, b: float, c: float) -> QuadraticSolution:
    """
    Solve ax^2 + bx + c = 0 over the real numbers.
    Falls back to a linear equation when a == 0.
    """
    av = CoreGuards.ensure_real_number(a, "a")
    bv = CoreGuards.ensure_real_number(b, "b")
    cv = CoreGuards.ensure_real_number(c, "c")

    if av == 0.0:
        if bv == 0.0:
            raise NumericalDomainError("Degenerate equation: both 'a' and 'b' are zero.")
        return QuadraticSolution(discriminant=0.0, roots=(MarginalGuards.normalize_signed_zero(-cv / bv),))

    disc = bv * bv - 4.0 * av * cv
    if disc < 0.0:
        return QuadraticSolution(discriminant=disc, roots=())
    if disc == 0.0:
        root = MarginalGuards.normalize_signed_zero(-bv / (2.0 * av))
        return QuadraticSolution(discriminant=0.0, roots=(root,))

    sqrt_d = math.sqrt(disc)
    r1 = MarginalGuards.normalize_signed_zero((-bv - sqrt_d) / (2.0 * av))
    r2 = MarginalGuards.normalize_signed_zero((-bv + sqrt_d) / (2.0 * av))
    return QuadraticSolution(discriminant=disc, roots=tuple(sorted((r1, r2))))


def dot_product(u: Sequence[float], v: Sequence[float]) -> float:
    """Скалярное произведение двух векторов одинаковой размерности."""
    uv = _validate_series(u)
    vv = _validate_series(v)
    if len(uv) != len(vv):
        raise NumericalDomainError(f"Vector dimension mismatch: {len(uv)} vs {len(vv)}.")
    return sum(x * y for x, y in zip(uv, vv))


def vector_norm(u: Sequence[float], p: float = 2.0) -> float:
    # 计算向量的 Lp 范数，默认 p=2（欧几里得范数）
    uv = _validate_series(u)
    pv = CoreGuards.ensure_real_number(p, "p")
    if pv <= 0.0:
        raise NumericalDomainError("Norm order p must be strictly positive.")
    total = sum(abs(x) ** pv for x in uv)
    return CoreGuards.ensure_finite_result(total ** (1.0 / pv), "vector_norm")


def matrix_multiply_2x2(
    m1: tuple[tuple[float, float], tuple[float, float]],
    m2: tuple[tuple[float, float], tuple[float, float]],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Multiply two 2x2 real matrices."""
    a = [[CoreGuards.ensure_real_number(m1[r][c], f"m1[{r}][{c}]") for c in range(2)] for r in range(2)]
    b = [[CoreGuards.ensure_real_number(m2[r][c], f"m2[{r}][{c}]") for c in range(2)] for r in range(2)]
    c00 = a[0][0] * b[0][0] + a[0][1] * b[1][0]
    c01 = a[0][0] * b[0][1] + a[0][1] * b[1][1]
    c10 = a[1][0] * b[0][0] + a[1][1] * b[1][0]
    c11 = a[1][0] * b[0][1] + a[1][1] * b[1][1]
    return ((c00, c01), (c10, c11))
