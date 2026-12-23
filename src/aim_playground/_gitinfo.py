"""Read a git working tree's commit and dirty flag from its files, without running git.

The core package never starts processes (SEC-001), so provenance reads ``.git`` directly:
``HEAD`` (a ref or a detached commit), loose refs and ``packed-refs`` for the commit, and the
index (versions 2 and 3) for the dirty flag. A tracked file counts as changed when it is
missing or its size or git blob hash differs from the index (a CRLF checkout of an LF blob, as
``core.autocrlf`` makes on Windows, counts as unchanged, as git counts it). Changes staged in
the index but not committed are not seen (that needs the commit's tree objects);
`GitState.dirty` is then False although ``git status`` would list them. An unreadable or
version-4 index gives ``dirty=None`` (unknown).
"""

from __future__ import annotations

import hashlib
import re
import struct
from pathlib import Path, PurePosixPath

__all__ = ["find_root", "head_commit", "worktree_dirty"]

_ENTRY_FIXED = 62  # ctime, mtime, dev, ino, mode, uid, gid, size (4 bytes each) + sha1 + flags
# A commit id is 40 (SHA-1) or 64 (SHA-256) hex digits. Anything else read from `.git` is not
# a commit: a crafted HEAD or ref file must not carry other text into run.json (SEC-017).
_COMMIT = r"[0-9a-f]{40}(?:[0-9a-f]{24})?"


def _commit(text: str) -> str | None:
    text = text.strip()
    return text if re.fullmatch(_COMMIT, text) else None


def _safe_ref(ref: str) -> bool:
    """A ref name git itself would write: under ``refs/``, relative, no ``..`` component."""
    parts = PurePosixPath(ref).parts
    return ref.startswith("refs/") and "\\" not in ref and ":" not in ref and ".." not in parts


def _safe_name(name: str) -> bool:
    """An index path inside the working tree (relative, no ``..`` component)."""
    parts = PurePosixPath(name).parts
    native = Path(name)
    return (
        bool(parts) and not name.startswith("/") and ".." not in parts
        and not native.is_absolute() and not native.drive
    )  # fmt: skip


def find_root(path: Path) -> tuple[Path, Path] | None:
    """(working-tree root, git directory) of the repository holding `path`, if any."""
    for folder in (path, *path.parents):
        dotgit = folder / ".git"
        if dotgit.is_dir():
            return folder, dotgit
        if dotgit.is_file():  # a worktree or submodule: "gitdir: <path>"
            text = dotgit.read_text(encoding="utf-8").strip()
            if text.startswith("gitdir:"):
                gitdir = Path(text.split(":", 1)[1].strip())
                return folder, gitdir if gitdir.is_absolute() else (folder / gitdir).resolve()
    return None


def _common_dir(gitdir: Path) -> Path:
    common = gitdir / "commondir"
    if common.is_file():
        rel = Path(common.read_text(encoding="utf-8").strip())
        return rel if rel.is_absolute() else (gitdir / rel).resolve()
    return gitdir


def head_commit(gitdir: Path) -> str | None:
    """The commit HEAD points at (40 hex digits), or None when it cannot be read."""
    try:
        head = (gitdir / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not head.startswith("ref:"):
        return _commit(head)
    ref = head.split(":", 1)[1].strip()
    if not _safe_ref(ref):  # e.g. `ref: ../../secret`: never read a file outside .git
        return None
    for base in (gitdir, _common_dir(gitdir)):
        loose = base / ref
        if loose.is_file():
            return _commit(loose.read_text(encoding="utf-8"))
    packed = _common_dir(gitdir) / "packed-refs"
    if packed.is_file():
        for line in packed.read_text(encoding="utf-8").splitlines():
            parts = line.split(" ", 1)
            if len(parts) == 2 and parts[1].strip() == ref:
                return _commit(parts[0])
    return None


def _sha1_blob(data: bytes) -> str:
    digest = hashlib.sha1(b"blob %d\0" % len(data), usedforsecurity=False)
    digest.update(data)
    return digest.hexdigest()


def _matches(path: Path, sha: str) -> bool:
    """Whether the file's content is the indexed blob `sha`.

    With ``core.autocrlf`` (the default on Windows) git stores LF in the blob and checks files
    out with CRLF, and judges them unchanged: so does this, comparing the CRLF -> LF form too.
    """
    data = path.read_bytes()
    if _sha1_blob(data) == sha:
        return True
    return b"\r\n" in data and _sha1_blob(data.replace(b"\r\n", b"\n")) == sha


def worktree_dirty(root: Path, gitdir: Path) -> bool | None:
    """True when a tracked file is missing or differs from the index; None if unreadable."""
    try:
        data = (gitdir / "index").read_bytes()
    except OSError:
        return None
    if len(data) < 12 or data[:4] != b"DIRC":
        return None
    version, count = struct.unpack(">II", data[4:12])
    if version not in (2, 3):
        return None
    pos = 12
    try:
        for _ in range(count):
            (mode,) = struct.unpack(">I", data[pos + 24 : pos + 28])
            (size,) = struct.unpack(">I", data[pos + 36 : pos + 40])
            sha = data[pos + 40 : pos + 60].hex()
            (flags,) = struct.unpack(">H", data[pos + 60 : pos + 62])
            extended = version == 3 and flags & 0x4000
            start = pos + _ENTRY_FIXED + (2 if extended else 0)
            end = data.index(b"\0", start)
            name = data[start:end].decode("utf-8", "surrogateescape")
            pos += (end - pos + 8) // 8 * 8  # entries are NUL-padded to a multiple of 8
            if mode >> 12 != 0b1000 or not _safe_name(name):  # symlinks, submodules: skipped
                continue
            file = root / name
            if not file.is_file():
                return True
            # The index's size is the working file's (CRLF included), so a size change is a
            # change; ctime, inode, uid and gid are not compared (Windows leaves them 0).
            if file.stat().st_size != size or not _matches(file, sha):
                return True
    except (struct.error, ValueError, OSError):
        return None
    return False
