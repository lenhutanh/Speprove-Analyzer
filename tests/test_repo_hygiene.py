import ast
import io
import re
import tokenize
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_INDEX_PATH = _ROOT / "docs" / "layout-and-index.md"
_LINK_PATTERN = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def _python_files() -> list[Path]:
    files: list[Path] = []
    for folder in ("src", "tests"):
        files.extend((_ROOT / folder).rglob("*.py"))
    return sorted(files)


def _has_docstring(node: ast.AST) -> bool:
    if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        return False
    if not node.body:
        return False
    first = node.body[0]
    return (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    )


@pytest.mark.ac(16)
def test_no_comments_or_docstrings_in_src_and_tests() -> None:
    violations: list[str] = []
    for path in _python_files():
        source = path.read_text(encoding="utf-8")
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.COMMENT:
                violations.append(f"{path.relative_to(_ROOT)}:{token.start[0]} comment")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if _has_docstring(node):
                lineno = getattr(node, "lineno", 1)
                violations.append(f"{path.relative_to(_ROOT)}:{lineno} docstring")
    assert not violations, f"Found comments/docstrings: {violations}"


@pytest.mark.ac(16)
def test_docs_index_lists_only_existing_files() -> None:
    assert _INDEX_PATH.exists(), "docs/layout-and-index.md does not exist"
    content = _INDEX_PATH.read_text(encoding="utf-8")
    targets = _LINK_PATTERN.findall(content)
    assert targets, "No links found in docs/layout-and-index.md"
    missing: list[str] = []
    for target in targets:
        if target.startswith(("http://", "https://", "#")):
            continue
        clean_target = target.split("#", 1)[0]
        resolved = (_INDEX_PATH.parent / clean_target).resolve()
        if not resolved.exists():
            missing.append(target)
    assert not missing, f"Missing files referenced in index: {missing}"
