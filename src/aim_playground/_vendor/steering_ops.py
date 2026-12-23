# Source: https://github.com/steering-vectors/steering-vectors  steering_vectors/steering_operators.py  (lines 1-51)  # noqa: E501
# Commit: 5459bd1287be642ec75a4ab000dc833262bcb7f4   Version: 0.12.2   Fetched: 2026-12-22
# Licence: MIT   Copyright (c) 2024 steering-vectors
# Mode: PORT        Changes: no torch import (`torch.norm(v)` -> `v.norm()`, so the module is
#                   importable without torch, as the core layering requires); the
#                   `PatchDeltaOperator` alias defined here instead of imported; type annotations
#                   on duck-typed tensors; docstrings rewritten; ablation keeps the last axis
#                   (`v.squeeze()` dropped: callers pass a 1-D direction or a [rows, 1, d] stack)
# Sync: frozen (the package pins transformers<5, so it cannot be a dependency; SPEC §6.3 row 11)
"""Steering operators: the activation delta that adds or ablates a steering vector (internal).

An operator maps ``(original_activation, steering_vector)`` to the *delta* added to the
activation. `aim_playground.mech.hooks` applies these deltas on a token span only. The functions
work on any tensor type with ``@``, ``*``, ``/``, ``.norm`` and ``.unsqueeze`` (torch tensors in
practice); they import nothing.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

__all__ = [
    "PatchDeltaOperator",
    "ablation_operator",
    "ablation_then_addition_operator",
    "addition_operator",
]

PatchDeltaOperator = Callable[[Any, Any], Any]
"""``(original_activation, steering_vector) -> delta`` to add to the activation."""


def addition_operator() -> PatchDeltaOperator:
    """Add the steering vector to the activation (the delta is the vector itself)."""

    def _addition_operator(_original_activation: Any, steering_vector: Any) -> Any:
        return steering_vector

    return _addition_operator


def ablation_operator() -> PatchDeltaOperator:
    """Erase the projection on the steering vector's direction (its length is ignored).

    The delta is ``-(a . v_hat) v_hat`` for unit ``v_hat = v / |v|``, so ``a + delta`` is
    orthogonal to ``v``. With a stack of directions ``v`` of shape ``[rows, 1, d]`` and an
    activation ``[rows, positions, d]``, each row is ablated along its own direction.
    """

    def _ablation_operator(original_activation: Any, steering_vector: Any) -> Any:
        norm_vec = steering_vector / steering_vector.norm(dim=-1, keepdim=True)
        return -1 * norm_vec * (original_activation * norm_vec).sum(-1).unsqueeze(-1)

    return _ablation_operator


def ablation_then_addition_operator() -> PatchDeltaOperator:
    """Ablate the direction, then add the steering vector (the two deltas summed)."""
    _ablation_operator = ablation_operator()
    _addition_operator = addition_operator()

    def _ablation_then_addition_operator(original_activation: Any, steering_vector: Any) -> Any:
        ablation_delta = _ablation_operator(original_activation, steering_vector)
        addition_delta = _addition_operator(original_activation, steering_vector)
        return ablation_delta + addition_delta

    return _ablation_then_addition_operator
