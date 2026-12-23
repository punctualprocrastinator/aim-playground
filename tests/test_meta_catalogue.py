"""Keeps TEST_PLAN.md and the test files in sync: one catalogue id per test, both ways."""

import ast
import re

import _helpers as H

ID = re.compile(r"^([A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*-\d{3})\b")
TESTS = H.HARNESS / "tests"


def ids_in_tests() -> dict[str, str]:
    found: dict[str, str] = {}
    for path in sorted(TESTS.rglob("test_*.py")):
        if (
            path.name == "test_smoke.py"
        ):  # the original 11 smoke tests, catalogued as SMOKE-001..011
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                doc = ast.get_docstring(node) or ""
                match = ID.match(doc)
                assert match, (
                    f"{path.name}::{node.name} has no catalogue id at the start of its docstring"
                )
                assert match[1] not in found, f"duplicate catalogue id {match[1]}"
                found[match[1]] = f"{path.relative_to(TESTS)}::{node.name}"
    return found


def test_every_test_has_a_unique_catalogue_id():
    """META-001 Each test function's docstring starts with a unique catalogue id."""
    assert len(ids_in_tests()) > 150


def test_catalogue_and_tests_agree():
    """META-003 Every id in TEST_PLAN.md has a test and every test id is in TEST_PLAN.md."""
    plan = (H.HARNESS / "TEST_PLAN.md").read_text(encoding="utf-8")
    in_plan = set(re.findall(r"^\| ((?:[A-Z][A-Z0-9]*-)+\d{3}) \|", plan, re.M)) - {
        f"SMOKE-{i:03d}" for i in range(1, 12)
    }
    in_tests = set(ids_in_tests())
    assert in_tests - in_plan == set(), "tests missing from TEST_PLAN.md"
    assert in_plan - in_tests == set(), "TEST_PLAN.md entries without a test"
