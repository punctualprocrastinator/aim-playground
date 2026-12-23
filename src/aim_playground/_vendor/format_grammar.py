# Source: https://github.com/msclar/formatspread  grammar_definition.py  (lines 7-41, 126)
# Commit: b7a4d63b97a96c7004354dd8dfd28adf00b2d69b   Version: none   Fetched: 2026-12-14
# Licence: MIT   Copyright (c) 2024 Melanie Sclar
# Mode: PORT      Changes: lambdas become named functions in name -> function dicts;
#                 no `random.seed(42)` at import; the (value, value) tuple duplication is dropped;
#                 ROMAN_NUMERALS moved from a class attribute to module level; type annotations
# Sync: frozen
"""Prompt-format grammar constants from FormatSpread (Sclar et al. 2024), internal.

Used by `aim_playground.variants.format`: a format variant may only use separators and item
wrappers from these lists, so "meaning-preserving format change" has a published definition.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

__all__ = [
    "CHOSEN_SEPARATOR_LIST",
    "CHOSEN_SEPARATOR_TEXT_AND_OPTION_LIST",
    "CHOSEN_SPACE_LIST",
    "ITEM_WRAPPER_LIST",
    "NUMBER_FORMAT_LIST",
    "ROMAN_NUMERALS",
    "TEXT_DESCRIPTOR_FN_LIST",
]

# removed '\n\n' to make sure this is only used between entries
CHOSEN_SEPARATOR_LIST: Final[list[str]] = ['', '::: ', ':: ', ': ', ' \n\t', '\n    ', ' : ', ' - ', ' ', '\n ', '\n\t', ':', '::', '- ', '\t']  # fmt: skip  # sep='' is used rarely, only for enumerations  # noqa: E501
CHOSEN_SPACE_LIST: Final[list[str]] = ['', ' ', '\n', ' \n', ' -- ',  '  ', '; \n', ' || ', ' <sep> ', ' -- ', ', ', ' \n ', ' , ', '\n ', '. ', ' ,  ']  # fmt: skip  # space='' is used a lot  # noqa: E501
CHOSEN_SEPARATOR_TEXT_AND_OPTION_LIST: Final[list[str]] = ['', ' ', '  ', '\t']  # fmt: skip

ROMAN_NUMERALS: Final[list[str]] = ['i', 'ii', 'iii', 'iv', 'v', 'vi', 'vii', 'viii', 'ix', 'x', 'xi', 'xii', 'xiii', 'xiv', 'xv']  # fmt: skip  # noqa: E501


def _identity(x: str) -> str:
    return x


def _title(x: str) -> str:
    return x.title()


def _upper(x: str) -> str:
    return x.upper()


def _lower(x: str) -> str:
    return x.lower()


TEXT_DESCRIPTOR_FN_LIST: Final[dict[str, Callable[[str], str]]] = {
    "lambda x: x": _identity,
    "lambda x: x.title()": _title,
    "lambda x: x.upper()": _upper,
    "lambda x: x.lower()": _lower,
}


def _paren(x: str) -> str:
    return f"({x})"


def _dot(x: str) -> str:
    return f"{x}."


def _close_paren(x: str) -> str:
    return f"{x})"


def _spaced_close_paren(x: str) -> str:
    return f"{x} )"


def _bracket(x: str) -> str:
    return f"[{x}]"


def _angle(x: str) -> str:
    return f"<{x}>"


ITEM_WRAPPER_LIST: Final[dict[str, Callable[[str], str]]] = {
    "lambda x: f'({x})'": _paren,
    "lambda x: f'{x}.'": _dot,
    "lambda x: f'{x})'": _close_paren,
    "lambda x: f'{x} )'": _spaced_close_paren,
    "lambda x: f'[{x}]'": _bracket,
    "lambda x: f'<{x}>'": _angle,
}


def _plus_one(x: int) -> str:
    return str(x + 1)


def _upper_letter(x: int) -> str:
    return chr(ord("A") + x)


def _lower_letter(x: int) -> str:
    return chr(ord("a") + x)


def _fraction_glyph(x: int) -> str:
    if x >= 12:
        raise ValueError("only 12 fraction-glyph numerals exist")
    return chr(0x215F + x + 1)


def _roman(x: int) -> str:
    return ROMAN_NUMERALS[x]


def _roman_upper(x: int) -> str:
    return ROMAN_NUMERALS[x].upper()


NUMBER_FORMAT_LIST: Final[dict[str, Callable[[int], str]]] = {
    "lambda x: x + 1": _plus_one,
    "lambda x: chr(ord('A') + x)": _upper_letter,
    "lambda x: chr(ord('a') + x)": _lower_letter,
    "lambda x: chr(0x215F + x + 1)": _fraction_glyph,
    "lambda x: EnumerationPromptFormat.ROMAN_NUMERALS[x]": _roman,
    "lambda x: EnumerationPromptFormat.ROMAN_NUMERALS[x].upper()": _roman_upper,
}
