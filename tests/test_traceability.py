import ast
import re
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_REQUIREMENTS = _ROOT / "docs" / "specs" / "scaffold" / "requirements.md"
_AC_ROW_PATTERN = re.compile(r"^\|\s*AC(\d+)\s*\|", re.MULTILINE)


def _extract_required_acs() -> set[int]:
    content = _REQUIREMENTS.read_text(encoding="utf-8")
    return {int(match) for match in _AC_ROW_PATTERN.findall(content)}


def _extract_tested_acs() -> set[int]:
    tested: set[int] = set()
    for path in (_ROOT / "tests").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    if (
                        isinstance(dec, ast.Call)
                        and isinstance(dec.func, ast.Attribute)
                        and dec.func.attr == "ac"
                        and dec.args
                        and isinstance(dec.args[0], ast.Constant)
                        and isinstance(dec.args[0].value, int)
                    ):
                        tested.add(dec.args[0].value)
    return tested


@pytest.mark.ac(15)
def test_every_acceptance_criterion_has_at_least_one_marked_test() -> None:
    required = _extract_required_acs()
    tested = _extract_tested_acs()
    missing = sorted(required - tested)
    assert not missing, f"Missing tests for AC: {missing}"
