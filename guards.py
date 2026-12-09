"""
Validation, sandboxing, and runtime integrity guards for the calculator engine.
"""

from __future__ import annotations

import ast
import math
import re
import threading
import unicodedata
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Iterable, TypeVar

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Исключения валидации и безопасности
# ---------------------------------------------------------------------------


class CalculatorError(Exception):
    """Базовое исключение для всех ошибок вычислений и проверок."""


class DivisionByZeroError(ZeroDivisionError, CalculatorError):
    """Возникает при попытке деления на ноль или возведения нуля в отрицательную степень."""


class NumericalDomainError(ValueError, CalculatorError):
    """Raised when an input or result is outside the valid real numerical domain."""


class ExpressionSecurityError(CalculatorError):
    """当数学表达式包含不允许的语法结构或潜在危险片段时抛出。"""


class IntegrityCheckError(RuntimeError, CalculatorError):
    """Raised when an internal consistency or redundancy check fails."""


# ---------------------------------------------------------------------------
# Журнал аудита проверок
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AuditRecord:
    guard_name: str
    category: str  # "essential" | "marginal" | "redundant"
    status: str  # "PASS" | "WARN" | "BLOCK"
    detail: str


@dataclass
class AuditLog:
    """Хранит историю срабатываний защитных механизмов с ограничением по памяти."""

    max_entries: int = 5000
    records: list[AuditRecord] = field(default_factory=list)

    def add(self, guard_name: str, category: str, status: str, detail: str) -> None:
        # 限制日志容量，避免长时间运行导致内存占用持续增长
        if len(self.records) >= self.max_entries:
            self.records = self.records[-(self.max_entries // 2) :]
        self.records.append(AuditRecord(guard_name, category, status, detail))

    def clear(self) -> None:
        self.records.clear()


# ---------------------------------------------------------------------------
# 核心安全校验（必要防护层）
# ---------------------------------------------------------------------------


class CoreGuards:
    """
    Основные проверки корректности типов, областей определения и безопасности AST.
    """

    MAX_EXPONENT: float = 10_000.0
    MAX_FACTORIAL_N: int = 10_000
    MAX_FIBONACCI_N: int = 10_000
    MAX_AST_DEPTH: int = 40
    MAX_AST_NODES: int = 250

    ALLOWED_AST_NODES = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Call,
        ast.Name,
        ast.Load,
        ast.Constant,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Pow,
        ast.BitAnd,
        ast.BitOr,
        ast.BitXor,
        ast.LShift,
        ast.RShift,
        ast.UAdd,
        ast.USub,
        ast.Invert,
    )

    @staticmethod
    def ensure_real_number(value: Any, name: str = "value") -> float:
        """
        Validate that `value` is a finite real number.
        Explicitly rejects `bool` because `isinstance(True, int)` is True in Python.
        """
        if isinstance(value, bool):
            raise TypeError(f"Expected numeric value for '{name}', got bool.")
        if not isinstance(value, (int, float, Decimal)):
            raise TypeError(
                f"Expected int, float, or Decimal for '{name}', got {type(value).__name__}."
            )
        num = float(value)
        if math.isnan(num) or math.isinf(num):
            raise NumericalDomainError(f"Parameter '{name}' must be finite, got {num}.")
        return num

    @staticmethod
    def ensure_integer(value: Any, name: str = "value") -> int:
        # 严格校验整数类型，排除布尔值干扰
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"Parameter '{name}' must be an int, got {type(value).__name__}.")
        return value

    @staticmethod
    def check_divisor(divisor: float) -> None:
        """Проверяет, что делитель является конечным ненулевым числом."""
        d = CoreGuards.ensure_real_number(divisor, "divisor")
        if d == 0.0:
            raise DivisionByZeroError("Division by zero is undefined.")

    @staticmethod
    def check_power_bounds(base: float, exponent: float) -> None:
        """
        Prevent resource exhaustion and float64 overflow when computing powers
        such as nested exponentiation (e.g. 9**9**9).
        """
        b = CoreGuards.ensure_real_number(base, "base")
        e = CoreGuards.ensure_real_number(exponent, "exponent")

        if abs(e) > CoreGuards.MAX_EXPONENT:
            raise NumericalDomainError(
                f"Exponent {e} exceeds maximum allowed magnitude ({CoreGuards.MAX_EXPONENT})."
            )
        if b == 0.0 and e < 0.0:
            raise DivisionByZeroError("Zero cannot be raised to a negative power.")
        if b < 0.0 and not e.is_integer():
            raise NumericalDomainError(
                "Raising a negative base to a fractional exponent produces a complex result."
            )
        if abs(b) > 1.0 and e > 0.0:
            est_log10 = e * math.log10(abs(b))
            if est_log10 > 300.0:
                raise NumericalDomainError(
                    f"Result magnitude (~1e{est_log10:.1f}) exceeds float64 safe range."
                )

    @staticmethod
    def ensure_finite_result(result: float, operation: str = "operation") -> float:
        # 确保计算结果既不是复数，也不是 NaN 或无穷大
        if isinstance(result, complex):
            raise NumericalDomainError(f"Complex output is not supported in {operation}.")
        if math.isnan(result) or math.isinf(result):
            raise NumericalDomainError(f"Non-finite result ({result}) produced by {operation}.")
        return result

    @classmethod
    def validate_ast(cls, tree: ast.AST, allowed_identifiers: Iterable[str]) -> None:
        """
        Traverse and validate an expression AST against a strict whitelist.
        Blocks attribute access, imports, comprehensions, lambdas, and dunder names.
        """
        allowed = set(allowed_identifiers)
        node_count = 0

        def _visit(node: ast.AST, depth: int) -> None:
            nonlocal node_count
            node_count += 1
            if depth > cls.MAX_AST_DEPTH:
                raise ExpressionSecurityError(
                    f"Expression nesting depth exceeds limit ({cls.MAX_AST_DEPTH})."
                )
            if node_count > cls.MAX_AST_NODES:
                raise ExpressionSecurityError(
                    f"Expression node count exceeds limit ({cls.MAX_AST_NODES})."
                )
            if not isinstance(node, cls.ALLOWED_AST_NODES):
                raise ExpressionSecurityError(
                    f"Disallowed AST node type: {type(node).__name__}"
                )
            if isinstance(node, ast.Constant):
                if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                    raise ExpressionSecurityError(
                        f"Only numeric constants are allowed, got {type(node.value).__name__}."
                    )
            if isinstance(node, ast.Name):
                if node.id.startswith("_") or node.id not in allowed:
                    raise ExpressionSecurityError(f"Unrecognized identifier: '{node.id}'")
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name):
                    raise ExpressionSecurityError("Only direct function calls are permitted.")
                if node.keywords:
                    raise ExpressionSecurityError("Keyword arguments are not permitted.")

            for child in ast.iter_child_nodes(node):
                _visit(child, depth + 1)

        _visit(tree, 0)


# ---------------------------------------------------------------------------
# Вспомогательные проверки (пограничная полезность)
# ---------------------------------------------------------------------------


class MarginalGuards:
    """
    Дополнительные проверки ввода и точности: очистка невидимых символов,
    нормализация -0.0 и мониторинг расхождения float относительно Decimal.
    """

    MAX_EXPRESSION_LENGTH: int = 2048
    INVISIBLE_CHARS = ("\u200b", "\u200c", "\u200d", "\ufeff", "\u00a0")

    @classmethod
    def sanitize_expression(cls, expression: str, audit: AuditLog | None = None) -> str:
        """
        Remove invisible formatting characters and normalize full-width Unicode
        digits/operators (NFKC) before parsing.
        """
        if not isinstance(expression, str):
            raise TypeError("Expression must be a string.")
        if len(expression) > cls.MAX_EXPRESSION_LENGTH:
            raise ExpressionSecurityError(
                f"Expression length {len(expression)} exceeds maximum ({cls.MAX_EXPRESSION_LENGTH})."
            )

        cleaned = expression
        modified = False
        for ch in cls.INVISIBLE_CHARS:
            if ch in cleaned:
                cleaned = cleaned.replace(ch, " " if ch == "\u00a0" else "")
                modified = True

        normalized = unicodedata.normalize("NFKC", cleaned).strip()
        if modified or normalized != expression.strip():
            if audit is not None:
                audit.add(
                    "UnicodeSanitizer",
                    "marginal",
                    "WARN",
                    "Normalized invisible or full-width characters in input.",
                )
        return normalized

    @staticmethod
    def normalize_signed_zero(value: float, audit: AuditLog | None = None) -> float:
        # 将 IEEE-754 负零 (-0.0) 规范化为标准 0.0，避免格式化输出异常
        if value == 0.0 and math.copysign(1.0, value) < 0:
            if audit is not None:
                audit.add("SignedZeroNormalizer", "marginal", "WARN", "Normalized -0.0 to 0.0.")
            return 0.0
        return value

    @staticmethod
    def monitor_decimal_drift(
        a: float,
        b: float,
        operator_symbol: str,
        float_result: float,
        audit: AuditLog | None = None,
    ) -> float:
        """
        Сверяет результат операции с плавающей точкой с вычислением в Decimal
        и фиксирует предупреждение в аудите при расхождении свыше 1e-12.
        """
        try:
            da, db = Decimal(str(a)), Decimal(str(b))
            if operator_symbol == "+":
                exact = da + db
            elif operator_symbol == "-":
                exact = da - db
            elif operator_symbol == "*":
                exact = da * db
            elif operator_symbol == "/" and db != 0:
                exact = da / db
            else:
                return float_result

            drift = abs(Decimal(str(float_result)) - exact)
            if drift > Decimal("1e-12") and audit is not None:
                audit.add(
                    "DecimalDriftMonitor",
                    "marginal",
                    "WARN",
                    f"Float drift {drift} observed for {a} {operator_symbol} {b}.",
                )
        except (InvalidOperation, ZeroDivisionError, OverflowError):
            pass
        return float_result


# ---------------------------------------------------------------------------
# 冗余校验层（防御性过度设计）
# ---------------------------------------------------------------------------


class RedundantGuards:
    """
    Additional defensive checks retained for strict runtime assurance:
    pre-parse lexical filtering, arithmetic invariant self-tests,
    lock-guarded redundant recomputation, and commutativity verification.
    """

    _COMPUTE_LOCK = threading.RLock()

    FORBIDDEN_TOKENS = (
        re.compile(r"__[a-zA-Z0-9_]+__"),
        re.compile(r"\b(import|exec|eval|compile|open|getattr|setattr|delattr|globals|locals)\b"),
        re.compile(r"\b(lambda|class|def|yield|await|async)\b"),
        re.compile(r"[;{}]"),
    )

    @classmethod
    def pre_parse_lexical_filter(cls, expression: str, audit: AuditLog | None = None) -> None:
        """
        Предварительная проверка строки регулярными выражениями до построения AST.
        Дублирует ограничения AST-валидатора на более раннем этапе.
        """
        for pattern in cls.FORBIDDEN_TOKENS:
            if pattern.search(expression):
                if audit is not None:
                    audit.add(
                        "PreParseLexicalFilter",
                        "redundant",
                        "BLOCK",
                        f"Matched forbidden token pattern: {pattern.pattern}",
                    )
                raise ExpressionSecurityError(
                    f"Expression rejected by pre-parse lexical filter: '{pattern.pattern}'"
                )
        if audit is not None:
            audit.add("PreParseLexicalFilter", "redundant", "PASS", "Lexical screen passed.")

    @staticmethod
    def verify_runtime_invariants(audit: AuditLog | None = None) -> bool:
        # 初始化前校验基础算术与常量环境是否正常
        checks = (
            (1 + 1 == 2),
            (0 * 1 == 0),
            (2 - 2 == 0),
            (True is not False),
            (math.isfinite(math.pi)),
            (math.isfinite(math.e)),
        )
        if not all(checks):
            raise IntegrityCheckError("Runtime arithmetic invariants failed verification.")
        if audit is not None:
            audit.add("RuntimeInvariantCheck", "redundant", "PASS", "Arithmetic invariants verified.")
        return True

    @classmethod
    def execute_with_redundant_verification(
        cls,
        fn: Callable[..., T],
        *args: Any,
        audit: AuditLog | None = None,
        **kwargs: Any,
    ) -> T:
        """
        Execute a deterministic computation twice under a re-entrant lock and
        confirm both evaluations agree before returning the result.
        """
        with cls._COMPUTE_LOCK:
            first = fn(*args, **kwargs)
            second = fn(*args, **kwargs)
            if first != second:
                raise IntegrityCheckError(
                    f"Redundant execution mismatch in {getattr(fn, '__name__', 'callable')}: "
                    f"{first!r} != {second!r}"
                )
            if audit is not None:
                audit.add(
                    "RedundantExecutionGuard",
                    "redundant",
                    "PASS",
                    f"Deterministic match confirmed for {getattr(fn, '__name__', 'callable')}.",
                )
            return first

    @staticmethod
    def verify_commutativity(
        a: float,
        b: float,
        fn: Callable[[float, float], float],
        audit: AuditLog | None = None,
    ) -> float:
        """
        Проверяет соблюдение свойства коммутативности f(a, b) == f(b, a)
        для симметричных бинарных операций.
        """
        direct = fn(a, b)
        reversed_val = fn(b, a)
        if not math.isclose(direct, reversed_val, rel_tol=1e-12, abs_tol=1e-15):
            if audit is not None:
                audit.add(
                    "CommutativityGuard",
                    "redundant",
                    "WARN",
                    f"Commutativity discrepancy: {direct} vs {reversed_val}.",
                )
        else:
            if audit is not None:
                audit.add("CommutativityGuard", "redundant", "PASS", "Commutativity confirmed.")
        return direct
