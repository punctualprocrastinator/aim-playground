"""The studio's chart helpers in plain JavaScript, run with node (skipped where node is missing)."""

from __future__ import annotations

import itertools
import json
import shutil
import subprocess
from pathlib import Path

import pytest

import aim_playground.studio

LABELS = Path(aim_playground.studio.__file__).parent / "static" / "js" / "labels.js"


def _layout(items: list[dict], **opts: float) -> list[dict]:
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs node to run the studio's JavaScript")
    script = (
        f"import {{ layoutLabels }} from {json.dumps(LABELS.as_uri())};\n"
        f"console.log(JSON.stringify(layoutLabels({json.dumps(items)}, {json.dumps(opts)})));\n"
    )
    done = subprocess.run(
        [node, "--input-type=module", "-e", script],
        capture_output=True, text=True, encoding="utf-8", timeout=60, check=True,
    )  # fmt: skip
    return json.loads(done.stdout)


def test_end_labels_never_overlap():
    """STUDIO-037 End-of-line labels never draw on top of each other: labels whose lines end at the same height merge into one ("@p2, @p3, @p4"), reference-line labels never merge with series labels, and the rest are nudged apart in order and kept inside the plot."""
    out = _layout(
        [
            {"y": 16, "text": "@p2", "group": "series"},
            {"y": 16.4, "text": "@p3", "group": "series"},
            {"y": 16, "text": "@p4", "group": "series"},
            {"y": 16, "text": "bag of words", "group": "ref"},
            {"y": 150, "text": "@p1", "group": "series"},
            {"y": 150, "text": "chance", "group": "ref"},
            {"y": 40, "text": "@p5", "group": "series"},
        ],
        gap=13, top=10, bottom=200,
    )  # fmt: skip
    texts = [o["text"] for o in out]
    assert "@p2, @p3, @p4" in texts and "bag of words" in texts and "chance" in texts
    assert sorted(texts) == sorted(["@p2, @p3, @p4", "bag of words", "@p5", "@p1", "chance"])
    ys = [o["y"] for o in out]
    assert all(b - a >= 13 - 1e-9 for a, b in itertools.pairwise(ys))
    assert all(10 <= y <= 200 for y in ys)
    crowded = _layout([{"y": 199, "text": f"s{i}"} for i in range(5)] + [{"y": 190, "text": "t"}],
                      gap=13, top=0, bottom=200)  # fmt: skip
    assert [o["text"] for o in crowded] == ["t", "s0, s1, s2, s3, s4"]
    assert crowded[-1]["y"] <= 200 and crowded[1]["y"] - crowded[0]["y"] >= 13
    assert _layout([{"y": None, "text": "missing"}]) == []
