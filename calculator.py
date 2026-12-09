"""
Core calculator engine with AST-based expression evaluation, memory registers,
named variables, calculation history with undo/redo, and an interactive CLI.
"""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Callable

import operations as ops
from guards import (
    AuditLog,
    CoreGuards,
    ExpressionSecurityError,
    MarginalGuards,
    NumericalDomainError,
    RedundantGuards,
)

# ---------------------------------------------------------------------------
# История вычислений и состояние памяти
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HistoryEntry:
    expression: str
    result: float
    angle_mode: str
    timestamp_utc: str


class HistoryManager:
    """Управляет журналом вычислений и стеком отмены/повтора (Undo/Redo)."""

    def __init__(self, max_items: int = 1000) -> None:
        self._max_items = max_items
        self._entries: list[HistoryEntry] = []
        self._redo_stack: list[HistoryEntry] = []

    def record(self, expression: str, result: float, angle_mode: str) -> HistoryEntry:
        entry = HistoryEntry(
            expression=expression,
            result=result,
            angle_mode=angle_mode,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
        )
        self._entries.append(entry)
        if len(self._entries) > self._max_items:
            self._entries.pop(0)
        # Новое вычисление сбрасывает ветку redo
        self._redo_stack.clear()
        return entry

    def undo(self) -> HistoryEntry | None:
        if not self._entries:
            return None
        entry = self._entries.pop()
        self._redo_stack.append(entry)
        return entry

    def redo(self) -> HistoryEntry | None:
        if not self._redo_stack:
            return None
        entry = self._redo_stack.pop()
        self._entries.append(entry)
        return entry

    @property
    def entries(self) -> list[HistoryEntry]:
        return list(self._entries)

    def clear(self) -> None:
        self._entries.clear()
        self._redo_stack.clear()

    def export_json(self) -> str:
        return json.dumps([asdict(e) for e in self._entries], indent=2, ensure_ascii=False)


class MemoryBank:
    """
    Provides classic calculator memory registers (M+, M-, MR, MC) alongside
    a validated dictionary of user-defined variables.
    """

    _VAR_NAME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]{0,31}$")

    def __init__(self, reserved_names: set[str]) -> None:
        self._register: float = 0.0
        self._variables: dict[str, float] = {}
        self._reserved = set(reserved_names)

    def memory_add(self, value: float) -> float:
        self._register = ops.add(self._register, value)
        return self._register

    def memory_sub(self, value: float) -> float:
        self._register = ops.sub(self._register, value)
        return self._register

    def memory_recall(self) -> float:
        return self._register

    def memory_clear(self) -> None:
        self._register = 0.0

    def set_variable(self, name: str, value: float) -> float:
        # 校验变量名格式并禁止覆盖内置函数或常量
        if not isinstance(name, str) or not self._VAR_NAME_RE.match(name):
            raise ExpressionSecurityError(f"Invalid variable identifier: '{name}'")
        if name in self._reserved:
            raise ExpressionSecurityError(f"Cannot overwrite reserved identifier: '{name}'")
        num = CoreGuards.ensure_real_number(value, name)
        self._variables[name] = MarginalGuards.normalize_signed_zero(num)
        return self._variables[name]

    def get_variable(self, name: str) -> float:
        if name not in self._variables:
            raise KeyError(f"Variable '{name}' is not defined.")
        return self._variables[name]

    def delete_variable(self, name: str) -> None:
        if name in self._variables:
            del self._variables[name]

    @property
    def variables(self) -> dict[str, float]:
        return dict(self._variables)


# ---------------------------------------------------------------------------
# 安全抽象语法树求值器
# ---------------------------------------------------------------------------


class SafeExpressionEvaluator:
    """
    Evaluates mathematical expressions strictly via Python's `ast` module.
    Never invokes `eval()` or `exec()`.
    """

    def __init__(self, audit: AuditLog | None = None) -> None:
        self._audit = audit

    def evaluate(
        self,
        expression: str,
        functions: dict[str, Callable[..., Any]],
        variables: dict[str, float],
    ) -> float:
        # 第一步：清洗不可见字符并标准化全角符号
        cleaned = MarginalGuards.sanitize_expression(expression, audit=self._audit)
        if not cleaned:
            raise ExpressionSecurityError("Expression cannot be empty.")

        # 第二步：词法预检（冗余防御层）
        RedundantGuards.pre_parse_lexical_filter(cleaned, audit=self._audit)

        # 第三步：解析 AST 并执行白名单校验
        try:
            tree = ast.parse(cleaned, mode="eval")
        except SyntaxError as exc:
            raise ExpressionSecurityError(f"Syntax error in expression: {exc.msg}") from exc

        allowed_identifiers = set(functions.keys()) | set(variables.keys())
        CoreGuards.validate_ast(tree, allowed_identifiers)

        # 第四步：递归求值并检查结果有效性
        raw_result = self._eval_node(tree.body, functions, variables)
        finite = CoreGuards.ensure_finite_result(float(raw_result), "expression")
        return MarginalGuards.normalize_signed_zero(finite, audit=self._audit)

    def _eval_node(
        self,
        node: ast.AST,
        functions: dict[str, Callable[..., Any]],
        variables: dict[str, float],
    ) -> float | int:
        if isinstance(node, ast.Constant):
            return node.value

        if isinstance(node, ast.Name):
            if node.id in variables:
                return variables[node.id]
            raise ExpressionSecurityError(f"Identifier '{node.id}' cannot be used as a value.")

        if isinstance(node, ast.UnaryOp):
            operand = self._eval_node(node.operand, functions, variables)
            if isinstance(node.op, ast.UAdd):
                return +CoreGuards.ensure_real_number(operand, "operand")
            if isinstance(node.op, ast.USub):
                return ops.neg(operand)
            if isinstance(node.op, ast.Invert):
                return ops.ProgrammerOps.bit_not(operand)
            raise ExpressionSecurityError(f"Unsupported unary operator: {type(node.op).__name__}")

        if isinstance(node, ast.BinOp):
            left = self._eval_node(node.left, functions, variables)
            right = self._eval_node(node.right, functions, variables)
            return self._apply_binop(node.op, left, right)

        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name)
            func_name = node.func.id
            if func_name not in functions:
                raise ExpressionSecurityError(f"Function '{func_name}' is not registered.")
            args = [self._eval_node(arg, functions, variables) for arg in node.args]
            return functions[func_name](*args)

        raise ExpressionSecurityError(f"Unsupported AST node: {type(node).__name__}")

    def _apply_binop(self, op_node: ast.operator, left: float | int, right: float | int) -> float | int:
        """Выполняет бинарную операцию с прохождением всех проверок безопасности."""
        if isinstance(op_node, ast.Add):
            return ops.add(left, right, audit=self._audit)
        if isinstance(op_node, ast.Sub):
            return ops.sub(left, right, audit=self._audit)
        if isinstance(op_node, ast.Mult):
            return ops.mul(left, right, audit=self._audit)
        if isinstance(op_node, ast.Div):
            return ops.div(left, right, audit=self._audit)
        if isinstance(op_node, ast.FloorDiv):
            return ops.floor_div(left, right, audit=self._audit)
        if isinstance(op_node, ast.Mod):
            return ops.mod(left, right, audit=self._audit)
        if isinstance(op_node, ast.Pow):
            return ops.power(left, right, audit=self._audit)
        if isinstance(op_node, ast.BitAnd):
            return ops.ProgrammerOps.bit_and(left, right)
        if isinstance(op_node, ast.BitOr):
            return ops.ProgrammerOps.bit_or(left, right)
        if isinstance(op_node, ast.BitXor):
            return ops.ProgrammerOps.bit_xor(left, right)
        if isinstance(op_node, ast.LShift):
            return ops.ProgrammerOps.shift_left(left, right)
        if isinstance(op_node, ast.RShift):
            return ops.ProgrammerOps.shift_right(left, right)
        raise ExpressionSecurityError(f"Unsupported binary operator: {type(op_node).__name__}")


# ---------------------------------------------------------------------------
# Главный класс калькулятора
# ---------------------------------------------------------------------------


class Calculator:
    """
    High-level calculator facade integrating expression parsing, scientific and
    statistical functions, memory management, history, and runtime audit logging.
    """

    def __init__(self, angle_mode: str = "rad") -> None:
        if angle_mode not in ("rad", "deg"):
            raise ValueError("angle_mode must be 'rad' or 'deg'.")

        self.audit = AuditLog()
        RedundantGuards.verify_runtime_invariants(audit=self.audit)

        self._angle_mode: str = angle_mode
        self._last_result: float = 0.0
        self.history = HistoryManager()
        self._evaluator = SafeExpressionEvaluator(audit=self.audit)

        reserved = set(ops.CONSTANTS.keys()) | set(self._build_function_table().keys()) | {"ans", "mem"}
        self.memory = MemoryBank(reserved_names=reserved)

    @property
    def angle_mode(self) -> str:
        return self._angle_mode

    @angle_mode.setter
    def angle_mode(self, mode: str) -> None:
        if mode not in ("rad", "deg"):
            raise ValueError("angle_mode must be 'rad' or 'deg'.")
        self._angle_mode = mode

    @property
    def last_result(self) -> float:
        return self._last_result

    def _build_function_table(self) -> dict[str, Callable[..., Any]]:
        """Собирает таблицу функций, доступных внутри строковых выражений."""
        mode = self._angle_mode
        return {
            "abs": ops.abs_val,
            "round": lambda x, ndigits=0: round(
                CoreGuards.ensure_real_number(x, "x"),
                CoreGuards.ensure_integer(int(ndigits), "ndigits"),
            ),
            "floor": lambda x: float(math.floor(CoreGuards.ensure_real_number(x, "x"))),
            "ceil": lambda x: float(math.ceil(CoreGuards.ensure_real_number(x, "x"))),
            "clamp": ops.clamp,
            "min": lambda *args: min(CoreGuards.ensure_real_number(a, "arg") for a in args)
            if args
            else (_raise_domain("min requires at least one argument")),
            "max": lambda *args: max(CoreGuards.ensure_real_number(a, "arg") for a in args)
            if args
            else (_raise_domain("max requires at least one argument")),
            "sqrt": ops.sqrt,
            "cbrt": ops.cbrt,
            "nth_root": ops.nth_root,
            "pow": lambda a, b: ops.power(a, b, audit=self.audit),
            "sin": lambda x: ops.sin(x, angle_mode=mode),
            "cos": lambda x: ops.cos(x, angle_mode=mode),
            "tan": lambda x: ops.tan(x, angle_mode=mode),
            "asin": lambda x: ops.asin(x, angle_mode=mode),
            "acos": lambda x: ops.acos(x, angle_mode=mode),
            "atan": lambda x: ops.atan(x, angle_mode=mode),
            "sinh": ops.sinh,
            "cosh": ops.cosh,
            "tanh": ops.tanh,
            "deg": ops.rad_to_deg,
            "rad": ops.deg_to_rad,
            "ln": ops.ln,
            "log": ops.log,
            "log10": ops.log10,
            "log2": ops.log2,
            "exp": ops.exp,
            "fact": lambda n: ops.factorial(_as_exact_int(n)),
            "factorial": lambda n: ops.factorial(_as_exact_int(n)),
            "perm": lambda n, k: ops.permutations(_as_exact_int(n), _as_exact_int(k)),
            "comb": lambda n, k: ops.combinations(_as_exact_int(n), _as_exact_int(k)),
            "gcd": lambda a, b: ops.gcd(_as_exact_int(a), _as_exact_int(b)),
            "lcm": lambda a, b: ops.lcm(_as_exact_int(a), _as_exact_int(b)),
            "fib": lambda n: ops.fibonacci(_as_exact_int(n)),
            "hypot": lambda a, b: math.hypot(
                CoreGuards.ensure_real_number(a, "a"), CoreGuards.ensure_real_number(b, "b")
            ),
            "mean": lambda *args: ops.mean(args),
            "median": lambda *args: ops.median(args),
            "pct_change": ops.percentage_change,
            "c2f": ops.celsius_to_fahrenheit,
            "f2c": ops.fahrenheit_to_celsius,
            "c2k": ops.celsius_to_kelvin,
            "bmi": ops.bmi,
        }

    def evaluate(self, expression: str) -> float:
        """
        Evaluate a mathematical expression string (or variable assignment `x = expr`),
        record it in history, and update `ans`.
        """
        cleaned = MarginalGuards.sanitize_expression(expression, audit=self.audit)
        if not cleaned:
            raise ExpressionSecurityError("Expression cannot be empty.")

        # 支持简单的单变量赋值语法，例如 x = 2 + 3
        assign_match = re.match(r"^([a-zA-Z][a-zA-Z0-9_]{0,31})\s*=\s*(.+)$", cleaned)
        if assign_match:
            var_name, rhs = assign_match.group(1), assign_match.group(2)
            value = self._evaluate_rhs(rhs)
            self.memory.set_variable(var_name, value)
            self._last_result = value
            self.history.record(cleaned, value, self._angle_mode)
            return value

        result = self._evaluate_rhs(cleaned)
        self._last_result = result
        self.history.record(cleaned, result, self._angle_mode)
        return result

    def _evaluate_rhs(self, rhs: str) -> float:
        variables = dict(ops.CONSTANTS)
        variables.update(self.memory.variables)
        variables["ans"] = self._last_result
        variables["mem"] = self.memory.memory_recall()
        return self._evaluator.evaluate(rhs, self._build_function_table(), variables)

    def undo(self) -> HistoryEntry | None:
        removed = self.history.undo()
        entries = self.history.entries
        self._last_result = entries[-1].result if entries else 0.0
        return removed

    def redo(self) -> HistoryEntry | None:
        restored = self.history.redo()
        if restored is not None:
            self._last_result = restored.result
        return restored

    # Прямые обёртки для программного использования
    def add(self, a: float, b: float) -> float:
        return ops.add(a, b, audit=self.audit)

    def sub(self, a: float, b: float) -> float:
        return ops.sub(a, b, audit=self.audit)

    def mul(self, a: float, b: float) -> float:
        return ops.mul(a, b, audit=self.audit)

    def div(self, a: float, b: float) -> float:
        return ops.div(a, b, audit=self.audit)


def _as_exact_int(value: float | int) -> int:
    """Проверяет, что переданное число является точным целым, и приводит его к int."""
    if isinstance(value, bool):
        raise TypeError("Boolean is not a valid integer argument.")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    raise NumericalDomainError(f"Expected an integer value, got {value!r}.")


def _raise_domain(msg: str) -> float:
    raise NumericalDomainError(msg)


# ---------------------------------------------------------------------------
# Интерактивный консольный интерфейс (REPL)
# ---------------------------------------------------------------------------


def _print_help() -> None:
    print(
        "\nCommands:\n"
        "  <expr>          Evaluate expression (e.g. sin(pi/2) + sqrt(16))\n"
        "  x = <expr>      Assign result to variable x\n"
        "  mode deg|rad    Switch trigonometric angle mode\n"
        "  m+ | m- | mr | mc   Memory register operations using last result\n"
        "  vars            Show user-defined variables\n"
        "  history         Show calculation history\n"
        "  undo | redo     Undo or redo last calculation\n"
        "  audit           Show last 10 guard audit events\n"
        "  quit | exit     Exit calculator\n"
    )


def run_cli() -> None:
    calc = Calculator(angle_mode="rad")
    print("Scientific Calculator CLI (type 'help' for commands, 'quit' to exit)")
    while True:
        try:
            raw = input(f"[{calc.angle_mode}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not raw:
            continue
        low = raw.lower()
        if low in ("quit", "exit"):
            break
        if low == "help":
            _print_help()
            continue
        if low == "mode deg":
            calc.angle_mode = "deg"
            print("Angle mode set to degrees.")
            continue
        if low == "mode rad":
            calc.angle_mode = "rad"
            print("Angle mode set to radians.")
            continue
        if low == "m+":
            print(f"Memory = {calc.memory.memory_add(calc.last_result)}")
            continue
        if low == "m-":
            print(f"Memory = {calc.memory.memory_sub(calc.last_result)}")
            continue
        if low == "mr":
            print(f"Memory = {calc.memory.memory_recall()}")
            continue
        if low == "mc":
            calc.memory.memory_clear()
            print("Memory cleared.")
            continue
        if low == "vars":
            print(calc.memory.variables or "(no variables)")
            continue
        if low == "history":
            for idx, item in enumerate(calc.history.entries, start=1):
                print(f"{idx}. {item.expression} = {item.result} [{item.angle_mode}]")
            continue
        if low == "undo":
            entry = calc.undo()
            print(f"Undid: {entry.expression}" if entry else "Nothing to undo.")
            continue
        if low == "redo":
            entry = calc.redo()
            print(f"Redid: {entry.expression} = {entry.result}" if entry else "Nothing to redo.")
            continue
        if low == "audit":
            for rec in calc.audit.records[-10:]:
                print(f"[{rec.category}/{rec.status}] {rec.guard_name}: {rec.detail}")
            continue

        try:
            result = calc.evaluate(raw)
            print(f"= {result:g}")
        except Exception as exc:
            print(f"Error: {exc}")


if __name__ == "__main__":
    run_cli()
