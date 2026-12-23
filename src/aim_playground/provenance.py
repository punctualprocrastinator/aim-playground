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

import hashlib
import platform
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, distributions, version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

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
    "redact",
    "redact_text",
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
_NAMED_ASSIGNMENT = r"(?i)(?<![\w.-])([\w.-]+)(\s*=\s*)(?!\[redacted\])([^\s\"',;&]+)"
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


def redact_text(text: str) -> str:
    """The text with anything that looks like a credential replaced by ``[redacted]``.

    Examples:
        >>> redact_text("curl -H 'Authorization: Bearer abcdefghijk123' https://x")
        "curl -H 'Authorization: [redacted]' https://x"
    """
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
    commit: str | None
    dirty: bool | None
    """True when tracked files differ from the commit; None when git could not tell."""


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
    dependency_sha256: str
    """`dependency_hash` of the environment the run used."""
    dependencies: int
    python: str
    python_implementation: str
    os: str
    platform: str
    seeds: list[int] = Field(default_factory=list[int])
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
                f"the {label} git tree at {state.root} has uncommitted changes: commit them so "
                "the data can be traced to exact code"
            )
    typed = [Path(sys.argv[0]).name, *sys.argv[1:]] if sys.argv else []  # no home paths
    scenario_sha = (
        hashlib.sha256(Path(scenario_file).read_bytes()).hexdigest() if scenario_file else None
    )
    return Provenance(
        run_id=run_id, kind=kind, mode=mode,
        harness_version=_version("aim-playground") or "unknown",
        inspect_version=_version("inspect-ai"),
        harness_git=harness_git, project_git=project if project != harness_git else None,
        lockfile=lock, lockfile_sha256=lock_sha, dependency_sha256=deps, dependencies=count,
        python=platform.python_version(), python_implementation=platform.python_implementation(),
        os=f"{platform.uname().system} {platform.release()}", platform=sys.platform,
        seeds=list(seeds), model=model, model_args=redact(dict(model_args or {})),
        config=redact(dict(config or {})), spec_versions=sorted(set(spec_versions)),
        scenario_format=scenario_format, scenario_sha256=scenario_sha, setting=setting,
        setting_version=setting_version, started_utc=started_utc or utc_now(),
        command=redact(list(command)), argv=redact(typed), warnings=warnings,
    )  # fmt: skip


# --- combining runs --------------------------------------------------------------------------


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
    }


def check_mixable(logs: Sequence[EvalLog], *, allow_mixed: bool = False) -> None:
    """Refuse to combine logs from mock and real runs, or from different spec/setting versions.

    Each would silently change what an analysis means: a mock run is not data about a model,
    and a different spec or setting version is a different stimulus. Pass ``allow_mixed=True``
    to combine them anyway (say so in the paper).

    Raises:
        MixedRunsError: The logs differ in kind, spec version, or setting version.
    """
    if allow_mixed or len(logs) < 2:
        return
    traits = [_log_traits(log) for log in logs]
    problems: list[str] = []
    for key, what in (
        ("kind", "mock and real runs"),
        ("spec_version", "different spec versions"),
        ("setting_version", "different setting (scenario) versions"),
    ):
        seen = sorted({t[key] for t in traits})
        if len(seen) > 1:
            problems.append(f"{what} ({', '.join(seen)})")
    if problems:
        raise MixedRunsError(
            "refusing to combine " + "; ".join(problems) + ". Analyse them separately, or pass "
            "allow_mixed=True if combining them is deliberate (and report it)."
        )
