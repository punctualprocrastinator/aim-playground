"""What the studio's Models screen shows.

Mock organisms, local Hugging Face models, the machine's hardware, and API providers with
whether a key is present.

API keys come only from environment variables or the operating system's keyring. This module
reports *whether* a key is present, never its value; the value is read only by `job_env`, which
puts it into the environment of the run's subprocess and nowhere else (not into run folders,
logs, the browser or the studio's settings file).
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Final

from .._install import pip_install

__all__ = [
    "KEYRING_SERVICE",
    "PROVIDERS",
    "Provider",
    "delete_key",
    "hardware",
    "job_env",
    "keyring_available",
    "local_models",
    "organisms",
    "providers",
    "store_key",
]

KEYRING_SERVICE: Final = "aim-playground"
"""Service name under which the studio stores API keys in the OS keyring."""


@dataclass(frozen=True)
class Provider:
    """An Inspect model provider that needs an API key."""

    name: str
    label: str
    env: str
    example: str


PROVIDERS: Final[tuple[Provider, ...]] = (
    Provider("openai", "OpenAI", "OPENAI_API_KEY", "openai/gpt-4o-mini"),
    Provider("anthropic", "Anthropic", "ANTHROPIC_API_KEY", "anthropic/<model>"),
    Provider("google", "Google", "GOOGLE_API_KEY", "google/gemini-2.0-flash"),
    Provider("mistral", "Mistral", "MISTRAL_API_KEY", "mistral/mistral-large-latest"),
    Provider("groq", "Groq", "GROQ_API_KEY", "groq/llama-3.1-8b-instant"),
    Provider("together", "Together AI", "TOGETHER_API_KEY", "together/<org>/<model>"),
    Provider("openrouter", "OpenRouter", "OPENROUTER_API_KEY", "openrouter/<org>/<model>"),
    Provider("grok", "xAI", "XAI_API_KEY", "grok/grok-3-mini"),
)


def organisms() -> list[dict[str, Any]]:
    """The ``aim/mock`` organisms: name, the leak it carries (if any) and its rule."""
    from .. import mock

    out: list[dict[str, Any]] = []
    for name, fn in sorted(mock.ORGANISMS.items()):
        doc = (fn.__doc__ or "").strip().splitlines()
        out.append(
            {"name": name, "leak": mock.LEAKS.get(name), "rule": doc[0] if doc else "",
             "model": "aim/mock", "model_args": {"organism": name}}
        )  # fmt: skip
    return out


# --- API keys -------------------------------------------------------------------------------


def keyring_available() -> bool:
    """Whether the ``keyring`` package is installed and has a usable backend."""
    if find_spec("keyring") is None:
        return False
    try:
        import keyring
        from keyring.backends.fail import Keyring as FailKeyring

        return not isinstance(keyring.get_keyring(), FailKeyring)
    except Exception:
        return False


def _keyring_get(env: str) -> str | None:
    if not keyring_available():
        return None
    import keyring

    try:
        value = keyring.get_password(KEYRING_SERVICE, env)
    except Exception:
        return None
    return value or None


def _provider(name: str) -> Provider:
    for p in PROVIDERS:
        if p.name == name:
            return p
    raise KeyError(name)


def providers() -> list[dict[str, Any]]:
    """Every provider with where its key is: ``"env"``, ``"keyring"`` or ``None`` (absent).

    The key's value is never part of the result.
    """
    out: list[dict[str, Any]] = []
    for p in PROVIDERS:
        source = "env" if os.environ.get(p.env) else "keyring" if _keyring_get(p.env) else None
        out.append({**asdict(p), "key": source, "present": source is not None})
    return out


def store_key(provider: str, value: str) -> None:
    """Save a provider's key in the OS keyring (write-only: it is never read back to a client).

    Raises:
        KeyError: Unknown provider.
        RuntimeError: No usable keyring.
        ValueError: An empty or multi-line value.
    """
    p = _provider(provider)
    value = value.strip()
    if not value or "\n" in value or len(value) > 4096:
        raise ValueError("the key must be one non-empty line")
    if not keyring_available():
        raise RuntimeError(
            "no OS keyring is available; set the environment variable "
            f"{p.env} before starting `aim studio` instead"
        )
    import keyring

    keyring.set_password(KEYRING_SERVICE, p.env, value)


def delete_key(provider: str) -> bool:
    """Remove a provider's key from the OS keyring; False if there was none.

    Raises:
        KeyError: Unknown provider.
    """
    p = _provider(provider)
    if _keyring_get(p.env) is None:
        return False
    import keyring

    keyring.delete_password(KEYRING_SERVICE, p.env)
    return True


def job_env(model: str) -> tuple[dict[str, str], list[str]]:
    """The environment for a run subprocess of `model`, and the secret values it carries.

    The key of `model`'s provider is added from the keyring when the environment lacks it. The
    returned secrets are what the job runner removes from every line of output it keeps.
    """
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["NO_COLOR"] = "1"
    env.setdefault("INSPECT_DISPLAY", "plain")
    secrets: list[str] = [env[p.env] for p in PROVIDERS if env.get(p.env)]
    prefix = model.split("/", 1)[0]
    for p in PROVIDERS:
        if p.name == prefix and not env.get(p.env):
            stored = _keyring_get(p.env)
            if stored:
                env[p.env] = stored
                secrets.append(stored)
    return env, secrets


# --- hardware -------------------------------------------------------------------------------


def _memory_bytes() -> int | None:
    try:
        import psutil

        return int(psutil.virtual_memory().total)
    except Exception:
        return None


def _nvidia() -> list[dict[str, Any]]:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return []
    try:
        out = subprocess.run(  # noqa: S603 - fixed argv, no shell
            [exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, encoding="utf-8", timeout=10, check=False,
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return []
    gpus: list[dict[str, Any]] = []
    for line in out.stdout.splitlines():
        name, _, mem = line.rpartition(",")
        if name.strip():
            try:
                total = int(float(mem.strip()) * 1024 * 1024)
            except ValueError:
                total = None
            gpus.append({"name": name.strip(), "memory_bytes": total})
    return gpus


_TORCH_PROBE = (
    "import json, torch\n"
    "cuda = torch.cuda.is_available()\n"
    "mps = bool(getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available())\n"
    "print(json.dumps({'version': torch.__version__, 'cuda': cuda,"
    " 'cuda_devices': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]"
    " if cuda else [], 'mps': mps}))\n"
)


def _torch_probe() -> dict[str, Any] | None:
    """Ask torch, in a separate interpreter, which devices it can use (never in the server)."""
    if find_spec("torch") is None:
        return None
    try:
        out = subprocess.run(  # noqa: S603 - our own interpreter, a fixed probe script
            [sys.executable, "-c", _TORCH_PROBE],
            capture_output=True, text=True, encoding="utf-8", timeout=120, check=False,
        )  # fmt: skip
        found: dict[str, Any] = json.loads(out.stdout.strip().splitlines()[-1])
        return found
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {"version": None, "cuda": False, "cuda_devices": [], "mps": False,
                "error": "torch is installed but could not be imported"}  # fmt: skip


@lru_cache(maxsize=1)
def hardware() -> dict[str, Any]:
    """CPU, memory, GPUs and the best device torch can use (``cuda``, ``mps`` or ``cpu``).

    Cached for the life of the server: the probe starts a Python interpreter.
    """
    torch_info = _torch_probe()
    gpus = _nvidia()
    apple = platform.system() == "Darwin" and platform.machine() == "arm64"
    if torch_info is not None and torch_info.get("cuda"):
        device = "cuda"
    elif torch_info is not None and torch_info.get("mps"):
        device = "mps"
    else:
        device = "cpu"
    notes: list[str] = []
    if gpus and (torch_info is None or not torch_info.get("cuda")):
        notes.append(
            "An NVIDIA GPU is present but torch cannot use it: install a CUDA build of torch "
            "(see the PyTorch install guide) to run local models on the GPU."
        )
    if apple and device == "cpu":
        notes.append("Apple silicon detected: a recent torch build can use the GPU through MPS.")
    if torch_info is None:
        notes.append("torch is not installed: local models and the mech tools need the [mech] "
                     f"extra ({pip_install('mech')}).")  # fmt: skip
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "memory_bytes": _memory_bytes(),
        "gpus": gpus,
        "apple_silicon": apple,
        "torch": torch_info,
        "device": device,
        "notes": notes,
    }


# --- local Hugging Face models --------------------------------------------------------------


def hf_cache_dir() -> Path:
    """The Hugging Face hub cache: ``$HF_HUB_CACHE``, ``$HF_HOME/hub``, else the default."""
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


_WEIGHTS = (".safetensors", ".bin", ".pt", ".gguf")


def local_models(cache: Path | None = None) -> list[dict[str, Any]]:
    """Models in the local Hugging Face cache, with their size on disk and whether weights exist.

    Reads folder names and ``config.json`` only; nothing is downloaded or loaded.
    """
    root = cache or hf_cache_dir()
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for folder in sorted(root.glob("models--*")):
        repo = folder.name.removeprefix("models--").replace("--", "/")
        weights = 0
        config: dict[str, Any] = {}
        for snap in (folder / "snapshots").glob("*"):
            for path in snap.rglob("*"):
                if path.is_file() and path.suffix in _WEIGHTS:
                    weights += path.stat().st_size
            cfg = snap / "config.json"
            if cfg.is_file() and not config:
                try:
                    config = json.loads(cfg.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    config = {}
        arch: Any = config.get("architectures") or []
        out.append(
            {
                "repo": repo,
                "model": f"hf/{repo}",
                "weights_bytes": weights,
                "has_weights": weights > 0,
                "architecture": arch[0] if isinstance(arch, list) and arch else None,
                "layers": config.get("num_hidden_layers"),
                "d_model": config.get("hidden_size"),
            }
        )
    return out
