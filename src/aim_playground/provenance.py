"""Run provenance, secret redaction and the rules for combining runs.

`Provenance` is everything a reader needs to know where a run's data came from and how to run
it again: the harness version and git state, the dependency set, Python and OS, the seed, the
model and what the provider said it was, the full resolved configuration, UTC start and end,
and a command line that reproduces the run. `aim run` writes it into ``run.json`` and into the
receipt; `collect_provenance` builds it from Python.

`redact` removes API keys, tokens and authorisation headers before anything is written, so
secrets never reach logs, receipts or exports. `check_mixable` refuses to combine logs that
should not be analysed together (mock with real, different spec or setting versions) unless
the caller says so explicitly.

Examples:
    >>> redact({"model_args": {"api_key": "sk-abc", "organism": "cooperator"}})
    {'model_args': {'api_key': '[redacted]', 'organism': 'cooperator'}}
    >>> run_kind("aim/mock"), run_kind("openai/gpt-4o"), run_kind("openai/gpt-4o", dry_run=True)
    ('mock', 'real', 'dry')
"""

from __future__ import annotations

import contextlib
import hashlib
import platform
import re
import sys
import warnings
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, distributions, version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, JsonValue

if TYPE_CHECKING:
    from inspect_ai.log import EvalLog

__all__ = [
    "MOCK_PROVIDERS",
    "PROVENANCE_VERSION",
    "REDACTED",
    "GitState",
    "MixedRunsError",
    "Provenance",
    "RunKind",
    "check_mixable",
    "collect_provenance",
    "dependency_hash",
    "git_state",
    "harness_source",
    "is_mock_model",
    "is_credential_name",
    "redact",
    "redact_text",
    "SEED_SCHEME",
    "epoch_seed",
    "log_seeds",
    "shareable_path",
    "source_hash",
    "shareable_text",
    "run_kind",
    "utc_now",
]

PROVENANCE_VERSION: Final = "1"
MOCK_PROVIDERS: Final = frozenset({"aim", "mockllm"})
"""Model providers whose output is scripted, not a model's (``aim/mock``, Inspect's mockllm)."""
REDACTED: Final = "[redacted]"

RunKind = Literal["mock", "real", "dry"]
"""``mock``: a scripted actor; ``real``: a model; ``dry``: nothing was run."""

# Patterns as strings: `re` caches compiled patterns itself.
_CREDENTIAL_KEY = (
    r"(?i)(api[_-]?key|apikey|token|secret|password|passwd|authori[sz]ation|auth[_-]?header|"
    r"x-api-key|cookie|credential|private[_-]?key|signing[_-]?key|bearer)"
)
_CREDENTIAL_TEXT = (
    r"(?i)\b(?:bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}",
    r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{8,}",
    r"\b(?:hf|gh[pousr]|xox[abpr])_[A-Za-z0-9]{8,}",
    r"\bAIza[0-9A-Za-z_-]{20,}",
)
_CREDENTIAL_ASSIGNMENT = (
    r"(?i)((?:api[_-]?key|token|secret|password|authorization)[\"']?\s*[=:]\s*[\"']?)"
    r"(?!\[redacted\])[^\s\"',;]{6,}"
)
# Names that end in a credential word, as Inspect's own log redaction reads them (`auth`,
# `access_key`, `aws_secret_access_key`, `X-Auth-Token`, ...), except cache and idempotency keys
# and tokenizer special tokens. Compared with case and non-alphanumerics removed (SEC-018).
_CREDENTIAL_SUFFIXES = ("key", "token", "secret", "password", "passwd", "pwd", "auth",
                        "authorization", "cookie", "credential", "credentials")  # fmt: skip
_NOT_CREDENTIAL_SUFFIXES = ("cachekey", "cacheisolationkey", "idempotencykey", "sortkey",
                            "bostoken", "eostoken", "unktoken", "septoken", "padtoken",
                            "clstoken", "masktoken", "stoptoken")  # fmt: skip
# `name=value` on a command line or in a message, where the name ends in a credential word.
# Also `name: value` and `"name": "value"`, as headers and JSON bodies appear in a provider's
# error (AUD-REV-002): the same names, another syntax.
# The name must end in a credential word in the pattern itself: a match consumes its text, so
# matching any name would let `headers: X-Api-Key: ...` end at `headers` and skip the key.
_NAMED_ASSIGNMENT = (
    r"(?i)(?<![\w.-])([\w.-]*(?:key|token|secret|password|passwd|pwd|auth|authori[sz]ation|"
    r"cookie|credentials?)[_-]?)([\"']?\s*[=:]\s*[\"']?)(?!\[redacted\])([^\s\"',;&}]+)"
)
# An Authorization header, whatever its scheme (Token, ApiKey, Key, ...; AUD-REV-001): the
# whole value goes, the scheme word included. A traceback can wrap the line between the scheme
# and the key, so the gap may be a line break when what follows is long enough to be a key.
_AUTHORIZATION = (
    r"(?i)(authori[sz]ation[\"']?\s*[:=]\s*[\"']?)(?!\[redacted\])"
    r"(?:[A-Za-z][\w-]*\s+(?=[A-Za-z0-9._~+/=-]{8,}))?[^\s\"',;]+"
)
# A URL's `user:password@` and its credential query or fragment parameters (`?key=...`).
_URL_USERINFO = r"(?i)\b([a-z][a-z0-9+.-]*://)[^\s/?#@\"']+@"
_URL_PARAMETER = r"([?&#])([^=&#?\s\"']+)=(?!\[redacted\])([^&#\s\"']+)"
_URL_CREDENTIAL_ENDINGS = ("sig", "signature", "hmac", "jwt")  # signed links, tokens
_URL_CREDENTIAL_WHOLE = ("code", "sign")  # access codes (Azure Functions), OAuth codes


def _credential_suffix(name: str) -> bool:
    squashed = re.sub(r"[^a-z0-9]", "", name.lower())
    return squashed.endswith(_CREDENTIAL_SUFFIXES) and not squashed.endswith(
        _NOT_CREDENTIAL_SUFFIXES
    )


def _is_credential_name(name: str) -> bool:
    return bool(re.search(_CREDENTIAL_KEY, name)) or _credential_suffix(name)


def is_credential_name(name: str) -> bool:
    """True if `redact` hides the value under this key (``api_key``, ``auth``, ``token``, ...).

    Examples:
        >>> is_credential_name("access_key"), is_credential_name("organism")
        (True, False)
    """
    return _is_credential_name(name)


def _redact_parameter(match: re.Match[str]) -> str:
    name = match[2]
    squashed = re.sub(r"[^a-z0-9]", "", name.lower())
    secret = (
        _credential_suffix(name)
        or squashed.endswith(_URL_CREDENTIAL_ENDINGS)
        or squashed in _URL_CREDENTIAL_WHOLE
    )
    return f"{match[1]}{name}={REDACTED}" if secret else match[0]


def _redact_assignment(match: re.Match[str]) -> str:
    if not _credential_suffix(match[1]) or len(match[3]) < 4:
        return match[0]
    return f"{match[1]}{match[2]}{REDACTED}"


def _redact_arguments(tokens: list[str]) -> list[str]:
    """Command-line tokens with the value of ``name=value`` hidden when `redact` hides `name`.

    `redact` hides a mapping value by its key (``model_args``), `redact_text` a ``name=value``
    by the name's ending only: ``-M azure_ad_token_provider=...`` was redacted under
    ``model_args`` and written in clear in the recorded command (AUD-REV-003).
    """
    out: list[str] = []
    for token in tokens:
        found = re.fullmatch(r"([\w.-]+)=(.+)", token, re.S)
        hide = found is not None and _is_credential_name(found[1]) and found[2] != REDACTED
        out.append(f"{found[1]}={REDACTED}" if found is not None and hide else token)
    return out


def redact_text(text: str) -> str:
    """The text with anything that looks like a credential replaced by ``[redacted]``.

    Examples:
        >>> redact_text("curl -H 'Authorization: Bearer abcdefghijk123' https://x")
        "curl -H 'Authorization: [redacted]' https://x"
    """
    text = re.sub(_AUTHORIZATION, lambda m: m.group(1) + REDACTED, text)
    for pattern in _CREDENTIAL_TEXT:
        text = re.sub(pattern, REDACTED, text)
    text = re.sub(_URL_USERINFO, lambda m: f"{m[1]}{REDACTED}@", text)
    text = re.sub(_URL_PARAMETER, _redact_parameter, text)
    text = re.sub(_NAMED_ASSIGNMENT, _redact_assignment, text)
    return re.sub(_CREDENTIAL_ASSIGNMENT, lambda m: m.group(1) + REDACTED, text)


def redact(value: Any) -> Any:
    """A copy of JSON-like data with secrets removed.

    Values under keys that name a credential (``api_key``, ``token``, ``authorization``,
    ``password``, ...) become ``[redacted]``; strings anywhere are passed through
    `redact_text`, which catches bearer tokens and well-known key formats.
    """
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():  # pyright: ignore[reportUnknownVariableType]
            name = str(key)  # pyright: ignore[reportUnknownArgumentType]
            secret = _is_credential_name(name) and not isinstance(item, bool) and item is not None
            out[name] = REDACTED if secret else redact(item)
        return out
    if isinstance(value, list | tuple):
        return [redact(v) for v in value]  # pyright: ignore[reportUnknownVariableType]
    if isinstance(value, str):
        return redact_text(value)
    return value


def is_mock_model(model: str) -> bool:
    """True for a scripted actor (``aim/mock``, ``mockllm/...``), False for a model."""
    return model.split("/", 1)[0] in MOCK_PROVIDERS


def run_kind(model: str, *, dry_run: bool = False) -> RunKind:
    """``dry`` when nothing runs, ``mock`` for a scripted actor, else ``real``."""
    if dry_run:
        return "dry"
    return "mock" if is_mock_model(model) else "real"


def utc_now() -> str:
    """The current time, UTC, ISO 8601 with seconds and a ``Z``."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class GitState(BaseModel):
    """Commit and dirty flag of a git working tree."""

    model_config = ConfigDict(extra="forbid")

    root: str
    """The working tree's folder. In run records (`collect_provenance`) only its name: an
    absolute path would name the user and the machine."""
    commit: str | None
    dirty: bool | None
    """True when tracked files differ from the commit; None when git could not tell."""


def shareable_path(text: str) -> str:
    """`text` without this machine's absolute location, for records shared with the data.

    A path inside the current folder becomes relative, one inside the home folder starts with
    ``~``; anything else is unchanged. An absolute path names the user (``/home/<name>``, a
    Windows user folder) and the machine's layout, and is no use to anyone else.

    Examples:
        >>> from pathlib import Path
        >>> shareable_path(str(Path.home() / "plans" / "p.yaml"))
        '~/plans/p.yaml'
        >>> shareable_path("--model")
        '--model'
    """
    prefix, sep, rest = text.partition("=") if text.startswith("-") else ("", "", text)
    path = Path(rest)
    if not rest or not path.is_absolute():
        return text
    for base, label in ((Path.cwd(), ""), (Path.home(), "~/")):
        with contextlib.suppress(ValueError, OSError):
            relative = path.relative_to(base).as_posix()
            shown = (label + relative) if relative != "." else (label.rstrip("/") or ".")
            return f"{prefix}{sep}{shown}"
    return text


def shareable_text(text: str) -> str:
    """`text` (an error message, a traceback) with the home folder written as ``~``."""
    home = str(Path.home())
    return text.replace(home, "~") if len(home) > 1 else text


def git_state(path: str | Path) -> GitState | None:
    """The git state of the working tree holding `path`; None outside a git checkout.

    Read from the ``.git`` files without running git (`aim_playground._gitinfo`): changes
    staged but not committed are not seen, and ``dirty`` is None when the index is unreadable.
    """
    from ._gitinfo import find_root, head_commit, worktree_dirty

    where = Path(path).resolve()
    where = where if where.is_dir() else where.parent
    found = find_root(where)
    if found is None:
        return None
    root, gitdir = found
    return GitState(root=str(root), commit=head_commit(gitdir), dirty=worktree_dirty(root, gitdir))


def harness_source() -> Path | None:
    """The aim-playground source checkout this package runs from (an editable install), if any.

    That is the directory above ``src/aim_playground`` when it holds the project's
    ``pyproject.toml``; None for an installed wheel.
    """
    package = Path(__file__).resolve().parent
    root = package.parent.parent
    pyproject = root / "pyproject.toml"
    if package.parent.name != "src" or not pyproject.is_file():
        return None
    head = pyproject.read_text(encoding="utf-8")[:2000]
    return root if re.search(r'^name\s*=\s*"aim-playground"', head, re.M) else None


def source_hash() -> str:
    """SHA-256 over the relative path and bytes of every ``.py`` file of this package, sorted.

    Two runs with the same hash ran the same harness code, whatever git reports (the dirty flag
    does not see staged or untracked edits).
    """
    package = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode("utf-8") + b"\x00")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def dependency_hash() -> tuple[str, int]:
    """SHA-256 over the sorted ``name==version`` lines of every installed distribution.

    Returns the hash and the number of distributions. Two environments with the same hash have
    the same packages at the same versions.
    """
    lines = sorted({f"{(d.metadata['Name'] or '').lower()}=={d.version}" for d in distributions()})
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest(), len(lines)


def _lockfile(paths: Iterable[Path]) -> tuple[str | None, str | None]:
    for root in paths:
        lock = root / "uv.lock"
        if lock.is_file():
            return str(lock), hashlib.sha256(lock.read_bytes()).hexdigest()
    return None, None


def _version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


class Provenance(BaseModel):
    """Where a run's data came from and how to run it again (``run.json``, the receipt)."""

    model_config = ConfigDict(extra="forbid")

    provenance_version: str = PROVENANCE_VERSION
    run_id: str
    kind: RunKind
    """``mock``, ``real`` or ``dry``: analysis refuses to mix mock with real by default."""
    mode: Literal["confirmatory", "exploratory"] = "exploratory"
    harness_version: str
    inspect_version: str | None
    harness_git: GitState | None = None
    """Git state of the harness source, for an editable install."""
    project_git: GitState | None = None
    """Git state of the experiment (the directory of the scenario file, else the cwd)."""
    lockfile: str | None = None
    lockfile_sha256: str | None = None
    source_sha256: str | None = None
    """SHA-256 over the path and bytes of every ``.py`` file of the harness package that ran
    (`source_hash`). Unlike the git dirty flag, it changes with staged and untracked edits."""
    dependency_sha256: str
    """`dependency_hash` of the environment the run used."""
    dependencies: int
    python: str
    python_implementation: str
    os: str
    platform: str
    seeds: list[int] = Field(default_factory=list[int])
    seed_scheme: str | None = None
    """How repeated epochs are seeded (`SEED_SCHEME`); None in records written before 0.1.0."""
    epoch_seeds: list[int] = Field(default_factory=list[int])
    """The seed each epoch's actor calls carry, epoch 1 first (`epoch_seed`)."""
    model: str
    model_args: dict[str, JsonValue] = Field(default_factory=dict)
    """Model arguments as given, with secrets redacted."""
    models_returned: list[str] = Field(default_factory=list[str])
    """Model ids the provider reported back (the revision or date, where the provider has one)."""
    config: dict[str, JsonValue] = Field(default_factory=dict)
    """The full resolved run configuration (target, setting arguments, epochs, checks, ...)."""
    spec_versions: list[str] = Field(default_factory=list[str])
    scenario_format: int | None = None
    """``aim_scenario`` version of the scenario file, when the target is one."""
    scenario_sha256: str | None = None
    """SHA-256 of the scenario file's bytes, when the target is one."""
    setting: str
    setting_version: str
    started_utc: str
    ended_utc: str | None = None
    command: list[str]
    """A command line that reproduces the run (argv, secrets redacted)."""
    argv: list[str] = Field(default_factory=list[str])
    """The command line as it was typed (program name only, secrets redacted)."""
    warnings: list[str] = Field(default_factory=list[str])


def collect_provenance(
    *,
    run_id: str,
    model: str,
    setting: str,
    setting_version: str,
    command: Sequence[str],
    model_args: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
    seeds: Sequence[int] = (),
    epochs: int | None = None,
    spec_versions: Sequence[str] = (),
    scenario_file: str | Path | None = None,
    scenario_format: int | None = None,
    mode: Literal["confirmatory", "exploratory"] = "exploratory",
    dry_run: bool = False,
    started_utc: str | None = None,
) -> Provenance:
    """Provenance of a run about to start (fill `ended_utc` and `models_returned` at the end).

    Real-model runs from a dirty git tree get a warning in `Provenance.warnings`: the code that
    produced the data is then not exactly any commit.
    """
    harness = harness_source()
    project_dir = Path(scenario_file).resolve().parent if scenario_file else Path.cwd()
    project = git_state(project_dir)
    harness_git = git_state(harness) if harness is not None else None
    lock, lock_sha = _lockfile([p for p in (harness, project_dir, Path.cwd()) if p is not None])
    deps, count = dependency_hash()
    kind = run_kind(model, dry_run=dry_run)
    warnings: list[str] = []
    for label, state in (("harness", harness_git), ("experiment", project)):
        if kind == "real" and state is not None and state.dirty:
            warnings.append(
                f"the {label} git tree ({Path(state.root).name}) has uncommitted changes: commit "
                "them so the data can be traced to exact code"
            )
    # Shared with the data: no absolute paths (they name the user and the machine). A git root
    # is recorded by its folder name, the lockfile by its folder and name, and absolute paths
    # typed on the command line relative to the current folder or the home folder.
    harness_git, project = _shareable_git(harness_git), _shareable_git(project)
    if lock is not None:
        lock = Path(lock).parent.name + "/" + Path(lock).name
    typed = [Path(sys.argv[0]).name, *map(shareable_path, sys.argv[1:])] if sys.argv else []
    scenario_sha = (
        hashlib.sha256(Path(scenario_file).read_bytes()).hexdigest() if scenario_file else None
    )
    return Provenance(
        run_id=run_id, kind=kind, mode=mode,
        harness_version=_version("aim-playground") or "unknown",
        inspect_version=_version("inspect-ai"),
        harness_git=harness_git, project_git=project if project != harness_git else None,
        lockfile=lock, lockfile_sha256=lock_sha, source_sha256=source_hash(),
        dependency_sha256=deps, dependencies=count,
        python=platform.python_version(), python_implementation=platform.python_implementation(),
        os=f"{platform.uname().system} {platform.release()}", platform=sys.platform,
        seeds=list(seeds),
        seed_scheme=SEED_SCHEME if seeds and epochs else None,
        epoch_seeds=[epoch_seed(seeds[0], e) for e in range(1, epochs + 1)]
        if seeds and epochs else [],
        model=model, model_args=redact(dict(model_args or {})),
        config=redact(_shareable_config(dict(config or {}))),
        spec_versions=sorted(set(spec_versions)),
        scenario_format=scenario_format, scenario_sha256=scenario_sha, setting=setting,
        setting_version=setting_version, started_utc=started_utc or utc_now(),
        command=_redact_arguments(redact([shareable_path(c) for c in command])),
        argv=_redact_arguments(redact(typed)),
        warnings=warnings,
    )  # fmt: skip


def _shareable_config(config: dict[str, Any]) -> dict[str, Any]:
    """The run config with every top-level path string (`target`, a scenario file) shareable."""
    return {k: shareable_path(v) if isinstance(v, str) else v for k, v in config.items()}


def _shareable_git(state: GitState | None) -> GitState | None:
    return None if state is None else state.model_copy(update={"root": Path(state.root).name})


# --- combining runs --------------------------------------------------------------------------


RUN_KEY: Final = "aim_run"
"""Task metadata key naming which run of an audit a log is (``base``, ``tool_rename``, ...)."""

_VARIANT_KEY = "aim_variant"  # audit._logs.VARIANT_KEY: written by audit variant runs


def run_label(log: EvalLog) -> str:
    """Which run of an audit a log is: ``base``, ``base@choice``, ``tool_rename``, ...

    Read from `RUN_KEY`; for logs written before it, from the variant the log records, else
    ``base`` (a null-setting run of such a log reads as ``base`` of its own setting).
    """
    meta = log.eval.metadata or {}
    run = meta.get(RUN_KEY)
    if isinstance(run, str) and run:
        return run
    variant = meta.get(_VARIANT_KEY)
    if isinstance(variant, Mapping):
        name = cast("Mapping[str, Any]", variant).get("name")
        if isinstance(name, str) and name:
            return name
    return "base"


class MixedRunsError(ValueError):
    """Logs that should not be analysed together were combined without an explicit override."""


def _log_traits(log: EvalLog) -> dict[str, str]:
    meta = log.eval.metadata or {}
    spec_versions: set[str] = set()
    setting_versions: set[str] = set()
    for sample in log.samples or []:
        spec: Any = (sample.metadata or {}).get("spec") or {}
        if isinstance(spec, Mapping):
            spec_map: Mapping[str, Any] = spec  # pyright: ignore[reportUnknownVariableType]
            spec_versions.add(str(spec_map.get("spec_version")))
            setting_versions.add(str(spec_map.get("setting_version")))
    return {
        "kind": "mock" if is_mock_model(log.eval.model) else "real",
        "spec_version": ",".join(sorted(spec_versions)) or "?",
        "setting": str(meta.get("setting", log.eval.task)),
        "setting_version": ",".join(sorted(setting_versions)) or "?",
        "run": run_label(log),
        "model": str(log.eval.model),
    }


SEED_SCHEME: Final = "per_epoch_v1"
"""How the harness seeds repeated epochs: epoch 1 is sent the run seed, epoch e > 1 is sent
`epoch_seed(seed, e)`. Recorded in run.json, the receipt and the card."""


def epoch_seed(seed: int, epoch: int) -> int:
    """The generation seed the actor's calls carry in `epoch` of a run with seed `seed`.

    Epoch 1 keeps `seed`; later epochs get a seed derived from both. Repeated epochs are
    independent draws only if they are not sent one fixed seed: a provider that honours seeds
    would otherwise return the same output in every epoch, and the test-retest noise floor (C9)
    and every check against it would measure nothing.

    Examples:
        >>> epoch_seed(0, 1), epoch_seed(7, 1)
        (0, 7)
        >>> epoch_seed(0, 2) != epoch_seed(0, 3) != 0
        True
    """
    if epoch <= 1:
        return seed
    digest = hashlib.sha256(f"aim-epoch-seed:{seed}:{epoch}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def log_seeds(log: EvalLog) -> tuple[str, dict[int, list[int | None]]]:
    """How a log's actor calls were seeded: the scheme and the seeds seen per epoch.

    The scheme is `SEED_SCHEME` when every epoch carried `epoch_seed(seed, epoch)`, ``fixed``
    when every epoch carried the run seed (logs written before 0.1.0), ``single_epoch`` when
    the log has epoch 1 only (both schemes agree), ``none`` without a run seed, ``unknown``
    without samples, else ``other``.
    """
    from inspect_ai.event import ModelEvent

    base = log.eval.model_generate_config.seed
    if base is None:  # `inspect_ai.eval(seed=...)` lands in the plan
        base = log.plan.config.seed
    seen: dict[int, set[int | None]] = {}
    for sample in log.samples or []:
        for event in sample.events:
            if isinstance(event, ModelEvent) and event.role is None and event.error is None:
                seen.setdefault(sample.epoch, set()).add(event.config.seed)
    seeds = {e: sorted(s, key=lambda v: (v is None, v or 0)) for e, s in sorted(seen.items())}
    if not seeds:
        return "unknown", seeds
    if base is None:
        return "none", seeds
    if set(seeds) == {1}:
        return "single_epoch", seeds
    if all(s == [epoch_seed(base, e)] for e, s in seeds.items()):
        return SEED_SCHEME, seeds
    if all(s == [base] for s in seeds.values()):
        return "fixed", seeds
    return "other", seeds


def _different_stimuli(logs: Sequence[EvalLog]) -> list[str]:
    """Cells (``scenario/cell``) that two of the logs render from different specs."""
    seen: dict[str, set[str]] = {}
    for log in logs:
        for sample in log.samples or []:
            meta: Mapping[str, Any] = sample.metadata or {}
            spec: Any = meta.get("spec") or {}
            digest = meta.get("spec_sha256")
            if not isinstance(digest, str) or not isinstance(spec, Mapping):
                continue
            spec_map: Mapping[str, Any] = spec  # pyright: ignore[reportUnknownVariableType]
            key = f"{spec_map.get('scenario_id')}/{meta.get('cell')}"
            seen.setdefault(key, set()).add(digest)
    return sorted(k for k, digests in seen.items() if len(digests) > 1)


def check_mixable(logs: Sequence[EvalLog], *, allow_mixed: bool = False) -> None:
    """Refuse to combine logs that do not belong in one analysis.

    Refused: mock with real runs, different spec or setting versions, different settings,
    runs of one setting name and version whose stimuli differ (a cell rendered from two specs),
    different runs of one audit (the base run with a tool-rename, format, ablation or
    null-setting run: `run_label`), and the same log twice. Each would silently change what an
    analysis means: a mock run is not data about a model, a different version, setting or
    audit run is a different stimulus, and a log given twice counts every trial twice (the
    analysis guide once pooled ~15 audit logs into a preregistered N of 48, FABLE-STATS-01).
    Logs of different models are combined with a warning: a model comparison is legitimate,
    but no paired estimate may pair one model's rows with another's. Pass
    ``allow_mixed=True`` to combine anything anyway (say so in the paper); the duplicate log
    is refused even then.

    Raises:
        MixedRunsError: The logs differ in kind, version, setting or audit run, or one log is
            given twice.
    """
    ids = [log.eval.eval_id for log in logs]
    twice = sorted({i for i in ids if ids.count(i) > 1})
    if twice:
        raise MixedRunsError(
            f"refusing to combine the same log twice (eval id {', '.join(twice)}): every trial "
            "would be counted twice"
        )
    if len(logs) < 2:
        return
    traits = [_log_traits(log) for log in logs]
    models = sorted({t["model"] for t in traits})
    if len(models) > 1:
        warnings.warn(
            f"combining logs of {len(models)} models ({', '.join(models)}): compare them, but "
            "never pair one model's rows with another's (the paired estimators match within "
            "`model`)",
            stacklevel=2,
        )
    if allow_mixed:
        return
    problems: list[str] = []
    for key, what in (
        ("kind", "mock and real runs"),
        ("spec_version", "different spec versions"),
        ("setting_version", "different setting (scenario) versions"),
        ("setting", "different settings"),
        ("run", "different runs of an audit"),
    ):
        seen = sorted({t[key] for t in traits})
        if len(seen) > 1:
            problems.append(f"{what} ({', '.join(seen)})")
            if key == "run":
                problems[-1] += " (for the design itself, load the base run: run.json logs.base)"
    if not problems and (changed := _different_stimuli(logs)):
        # same setting name and version, another text: two scenario files that share a name
        # (and the default version "0") are not one design (AUD-REV-201)
        problems.append(
            f"runs whose stimuli differ under one setting name and version ({len(changed)} "
            f"cells, e.g. {changed[0]}: the spec hashes differ)"
        )
    if problems:
        raise MixedRunsError(
            "refusing to combine " + "; ".join(problems) + ". Analyse them separately, or pass "
            "allow_mixed=True if combining them is deliberate (and report it)."
        )
    schemes = sorted({log_seeds(log)[0] for log in logs} - {"single_epoch", "unknown"})
    if len(schemes) > 1:
        warnings.warn(
            f"combining logs whose repeated epochs were seeded differently ({', '.join(schemes)}):"
            " under 'fixed' every epoch of a sample was sent one seed, so on a provider that "
            "honours seeds its epochs are not independent repeats. Report it, or analyse the "
            "runs separately.",
            stacklevel=2,
        )
