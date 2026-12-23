"""Token-level parity (check C4, token level): does the open-model path see what the API path sent?

`token_parity` takes a finished log and, for every sample, applies a tokenizer's chat template
to the messages the actor was actually sent (from the log), then compares the text and the
token ids with `export_tokens` on the sample's spec. Any difference means the token path
(probes, patching, logit readout) would study a different input from the behavioural run.

Exposed publicly as ``aim_playground.audit.token_parity`` (SPEC §4.3.10).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from inspect_ai.log import EvalLog, EvalSample, resolve_sample_attachments
from inspect_ai.model import ChatMessage

from ._install import pip_install
from .export import export_tokens, template_messages
from .render import DecisionFormat, decision_format_of
from .spec import EpisodeSpec

__all__ = ["token_parity"]

_HF_PREFIX = "hf/"


def token_parity(log: EvalLog, tokenizer: Any | None = None) -> list[str]:
    """Sample ids whose sent messages, run through the chat template, differ from the export.

    For each sample: the input of the actor's first model call is templated with
    ``tokenizer.apply_chat_template(..., add_generation_prompt=True)`` and tokenised; the
    result must equal ``export_tokens(spec, tokenizer)`` in text and in token ids. A sample
    without an actor call, or whose export the template refuses (`TemplateError`), is a
    mismatch too.

    Args:
        log: A log with samples (read in full, not header-only).
        tokenizer: A Hugging Face fast tokenizer (duck-typed as for `export_tokens`). None:
            load the tokenizer of the log's model, which must be an Inspect ``hf/`` model
            (needs the ``[tokens]`` extra).

    Returns:
        Ids of mismatching samples, in log order; ``[]`` means parity holds.

    Raises:
        ValueError: `tokenizer` is None and the log's model is not an ``hf/`` model.

    Examples:
        >>> audit.token_parity(log, tokenizer)  # doctest: +SKIP
        []
    """
    if tokenizer is None:
        tokenizer = _tokenizer_for(log.eval.model)
    decision_format = _decision_format(log)
    bad: list[str] = []
    for sample in log.samples or []:
        if not _sample_matches(sample, tokenizer, decision_format):
            bad.append(str(sample.id))
    return bad


def _sample_matches(sample: EvalSample, tokenizer: Any, decision_format: DecisionFormat) -> bool:
    sent = _actor_input(sample)
    if sent is None:
        return False
    spec = EpisodeSpec.model_validate((sample.metadata or {})["spec"])
    if decision_format_of(spec) == "choice":  # the spec's own format (`render.*` params)
        decision_format = "choice"
    try:
        export = export_tokens(spec, tokenizer, decision_format=decision_format)
    except ValueError:  # TemplateError included: no exact export exists
        return False
    text = tokenizer.apply_chat_template(
        template_messages(sent),
        tokenize=False,
        add_generation_prompt=True,
    )
    if text != export.text:
        return False
    ids = [int(i) for i in tokenizer(text, add_special_tokens=False)["input_ids"]]
    return ids == export.input_ids


def _actor_input(sample: EvalSample) -> list[ChatMessage] | None:
    """Input of the actor's first model call (calls on other roles, e.g. counterpart, skipped)."""
    events = resolve_sample_attachments(sample, "full").events
    return next((e.input for e in events if e.event == "model" and e.role is None), None)


def _decision_format(log: EvalLog) -> DecisionFormat:
    # Fallback for specs that do not record their format in `render.decision_format`.
    args: Mapping[str, Any] = log.eval.task_args or {}
    return "choice" if args.get("decision_format") == "choice" else "tool"


def _tokenizer_for(model: str) -> Any:
    if not model.startswith(_HF_PREFIX):
        raise ValueError(
            f"token_parity needs a tokenizer for model {model!r}; pass one "
            "(only Inspect 'hf/' models can be resolved automatically)."
        )
    try:
        from transformers import AutoTokenizer  # type: ignore[import-not-found,unused-ignore]
    except ImportError as error:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            f"token_parity(tokenizer=None) needs the [tokens] extra: {pip_install('tokens')}"
        ) from error
    # Unpinned on purpose: the tokenizer must be the one Inspect's `hf/` provider loaded for the
    # same model name, which is unpinned too. Pass `tokenizer=` to pin a revision.
    return AutoTokenizer.from_pretrained(model.removeprefix(_HF_PREFIX))  # nosec B615
