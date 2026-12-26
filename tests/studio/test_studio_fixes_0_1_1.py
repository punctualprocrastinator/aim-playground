"""Regression tests for the Studio fixes of 0.1.1 (docs/dev/fixes-0.1.1.md)."""

from __future__ import annotations


def test_scenario_text_that_is_not_valid_unicode_is_a_400(studio):
    """STUDIO-098 Scenario text with a lone surrogate (JSON `"\\ud800"`) is refused with 400 and a message by validation and by saving; both answered 500 with a UnicodeEncodeError in the server log, and nothing is saved."""
    body = b'{"text": "name: x\\n# \\ud800\\n", "name": "x.yaml"}'
    headers = {"content-type": "application/json"}
    checked = studio.client.post("/api/validate", content=body, headers=headers)
    assert checked.status_code == 400 and "not valid text" in checked.text
    saved = studio.client.put("/api/scenarios/x.yaml", content=body, headers=headers)
    assert saved.status_code == 400 and "not valid text" in saved.text
    assert "x.yaml" not in studio.client.get("/api/scenarios").text
