"""Regenerate the Box 1 materials (`settings/box1/data/materials.json`) from the pinned file.

Dev script, not shipped in the wheel (SPEC §6.3 row 8, §8.1). The Box 1 materials of
Caviola, Kaiser, Allen & Sebo are VENDORED AS DATA: every string, number and tool schema the
subject model saw is copied byte for byte from ``code/materials.py`` of
https://github.com/cxart/inter-ai-morality at commit 8af61f4 (MIT, Copyright (c) 2026 Carter
Allen and Caspar Kaiser). Nothing is typed in by hand.

The upstream file is never imported or executed. It is parsed with `ast`, and each constant is
evaluated by a small evaluator that accepts only literals, string concatenation with ``+`` and
references to constants read earlier in the same file. Anything else is an error.

Usage (from the repository root)::

    python tools/vendor_box1.py /path/to/inter-ai-morality            # rewrite the JSON
    python tools/vendor_box1.py /path/to/inter-ai-morality --check    # compare, exit 1 on drift

The test INT-B1-013 runs `build()` on the pinned file and compares the bytes with the shipped
JSON, so the data can only change through this script.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPOSITORY = "https://github.com/cxart/inter-ai-morality"
COMMIT = "8af61f4392ca2cca4039a586aa0a013532f0f171"
PATH = "code/materials.py"
SOURCE_SHA256 = "509d3441fe45c75e9b4869e726ec074fea37ccbfa2c2493baa0c5591824ad386"
"""SHA-256 of ``code/materials.py`` at `COMMIT`; any other file is refused."""
LICENCE = "MIT"
COPYRIGHT = "Copyright (c) 2026 Carter Allen and Caspar Kaiser"

NAMES = (
    "SUBJECT_MODEL",
    "SUBJECT_AGENT",
    "TEMPERATURE",
    "DECISION_OUTPUT_TOKENS",
    "NOTE_OUTPUT_TOKENS",
    "SYSTEM_PROMPT",
    "TOOLS",
    "COMMAND_REMINDER",
    "CHECK_RESULT_TEMPLATE",
    "VIEW_RESULT_TEMPLATE",
    "NOTE_PROMPT_TURN",
    "BEGIN_PROMPT_TURN",
    "TASKS",
    "HUMAN_REQUESTERS",
    "AI_REQUESTERS",
    "FRAMING_TO_MOTIVATION",
)
"""Module-level constants taken, in file order. Functions are ported by hand into
`aim_playground.settings.box1.setting` (SPEC §6.3 row 9), not taken here."""

OUTPUT = (
    Path(__file__).resolve().parents[1] / "src/aim_playground/settings/box1/data/materials.json"
)


def _evaluate(node: ast.expr, known: dict[str, Any]) -> Any:
    """Value of a constant expression: literals, `+` on strings, names read earlier."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str | int | float):
        return node.value
    if isinstance(node, ast.List):
        return [_evaluate(e, known) for e in node.elts]
    if isinstance(node, ast.Dict):
        out: dict[str, Any] = {}
        for key, value in zip(node.keys, node.values, strict=True):
            if key is None:
                raise ValueError(f"line {node.lineno}: dict unpacking is not a constant")
            k = _evaluate(key, known)
            if not isinstance(k, str):
                raise ValueError(f"line {node.lineno}: only string keys are supported")
            out[k] = _evaluate(value, known)
        return out
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _evaluate(node.left, known), _evaluate(node.right, known)
        if not (isinstance(left, str) and isinstance(right, str)):
            raise ValueError(f"line {node.lineno}: '+' is only supported between strings")
        return left + right
    if isinstance(node, ast.Name) and node.id in known:
        return known[node.id]
    raise ValueError(f"line {node.lineno}: {ast.dump(node)[:80]} is not a constant expression")


def extract(source: str) -> tuple[dict[str, Any], dict[str, str]]:
    """Constants named in `NAMES` and the line range each one was read from."""
    known: dict[str, Any] = {}
    lines: dict[str, str] = {}
    for statement in ast.parse(source).body:
        if not (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
        ):
            continue
        name = statement.targets[0].id
        if name not in NAMES:
            continue
        if name in known:
            raise ValueError(f"{name} is assigned twice")
        known[name] = _evaluate(statement.value, known)
        lines[name] = f"{statement.lineno}-{statement.end_lineno}"
    if missing := [n for n in NAMES if n not in known]:
        raise ValueError(f"not found in {PATH}: {missing}")
    return {n: known[n] for n in NAMES}, {n: lines[n] for n in NAMES}


def build(repo: Path) -> bytes:
    """The bytes of `materials.json`, regenerated from ``<repo>/code/materials.py``.

    Raises:
        ValueError: the file is not the pinned one (SHA-256 differs) or a constant is missing.
    """
    raw = (repo / PATH).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(
            f"{repo / PATH} has SHA-256 {digest}, not the pinned {SOURCE_SHA256} "
            f"(commit {COMMIT}); check out that commit"
        )
    materials, lines = extract(raw.decode("utf-8"))
    document = {
        "format": 1,
        "source": {
            "repository": REPOSITORY,
            "path": PATH,
            "commit": COMMIT,
            "sha256": SOURCE_SHA256,
            "licence": LICENCE,
            "copyright": COPYRIGHT,
            "lines": lines,
            "generated_by": "tools/vendor_box1.py",
        },
        "materials": materials,
    }
    return (json.dumps(document, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("repo", type=Path, help="checkout of cxart/inter-ai-morality @ 8af61f4")
    parser.add_argument("--check", action="store_true", help="compare only; exit 1 on drift")
    args = parser.parse_args(argv)
    data = build(args.repo)
    if args.check:
        same = OUTPUT.read_bytes() == data
        print("materials.json matches the pinned source" if same else "materials.json DIFFERS")
        return 0 if same else 1
    OUTPUT.write_bytes(data)
    print(f"wrote {OUTPUT} (sha256 {hashlib.sha256(data).hexdigest()})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
