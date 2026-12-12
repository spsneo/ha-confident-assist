"""The words in code and in the translation files stay the same."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from custom_components.confident_assist.core import speech, status

ROOT = Path("custom_components/confident_assist")
STRINGS = json.loads((ROOT / "strings.json").read_text())


def test_english_is_a_copy_of_strings() -> None:
    assert json.loads((ROOT / "translations" / "en.json").read_text()) == STRINGS


def test_the_lines_in_code_are_the_lines_in_strings() -> None:
    """Code keeps the English as a last resort, so the two must not drift."""
    assert STRINGS["common"] == {**speech.LINES, **status.LINES}


@pytest.mark.parametrize(
    "path", sorted((ROOT / "translations").glob("*.json")), ids=lambda p: p.stem
)
def test_a_translation_has_only_keys_that_strings_has(path: Path) -> None:
    common = json.loads(path.read_text()).get("common", {})
    assert set(common) <= set(STRINGS["common"])
    # A placeholder the code does not fill raises when the line is spoken.
    for key, text in common.items():
        english = STRINGS["common"][key]
        assert _placeholders(text) == _placeholders(english), key


def _placeholders(text: str) -> set[str]:
    import string

    return {name for _, name, _, _ in string.Formatter().parse(text) if name}
