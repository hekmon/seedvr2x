"""The command line's refusal of a card that torch's build carries no code for
(job.check_cuda_device; design, 2026-12-24, as the nodes refuse one, DESIGN.md, Repository and
apps, the nodes' registry conditions): on the torch the command line ships, 2.14.1+cu130, whose
build list is sm_75 to sm_120 with no PTX, a Pascal or Volta card would pass every other check
and meet a CUDA error at its first kernel ("no kernel image is available for execution on the
device", as torch 2.12.1+cu126's first kernel met on an RTX 5090, registry-study, 2026-12-15),
after its models were pulled and read.

It is asked before the model files are pulled or hashed, where torch is not yet imported into
seedvr2x's process, and mustn't be: memory.startup sets the allocator before torch's import, and a
torch loaded before it keeps the one it loaded with (DESIGN.md, Allocator). So the card is the
driver's (memory.cuda_card, through ctypes) and torch's build list a child's: a Python process of
the same interpreter imports torch and gives its version, its CUDA and its build list
(torch.cuda.get_arch_list(), which reads the build and makes no CUDA call), the card hidden from
it. Its import took 0.9 to 2.2 s, a CUDA build's and a CPU build's, Python's own start 0.01 s
(2026-12-24, WSL2's disk, the files in the page cache or just installed). Its answer is cached by
torch's installed distribution, read without importing it (importlib.metadata): its version, the
SHA-256 of its RECORD's text, which lists every file of it with its hash, and its location: the
cached answer about 10 ms at most (the key alone 8.4 to 10.3 ms on the shipped CUDA build, 2.6 on
the floors' CPU build). A torch installed again, another build or another environment is another
key; a distribution without RECORD is never cached. The child's answer is kept only where its torch
is the key's: its version the distribution's and its package directory the distribution's torch/,
both resolved, so that a torch whose files are links (uv's UV_LINK_MODE=symlink: each file a link
into uv's cache) is checked and another torch on sys.path is not taken for it.

Nothing is refused where anything is unread: the driver giving no card, a torch without its
distribution's record, a child that fails, times out or answers of another torch, a cache unreadable
or unwritable (a damaged cache: the child again, its answer written over it). Each said at debug;
torch's own checks after the model files decide, as before. A build list that names no
capability is taken as one that runs, said at WARNING, as the nodes take it and as torch's own
check takes an empty one."""

import contextlib
import hashlib
import importlib.metadata
import json
import logging
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from media.ffmpeg import NEW_GROUP, MediaError, ends_with_us
from seedvr2x import memory, probe
from seedvr2x.errors import JobError

logger = logging.getLogger("cli.torch_build")

# What the child runs: torch imported, its version, its CUDA and its build list, with the file it
# was imported from, as JSON on its last line. No CUDA call: get_arch_list reads the build's flags
# (torch/cuda/__init__.py in 2.14.1: `_cuda_getArchFlags`, no device asked), and the card is
# hidden from the child besides.
CHILD = (
    "import json, torch; print(json.dumps({'torch': str(torch.__version__),"
    " 'cuda': str(torch.version.cuda or ''), 'arches': list(torch.cuda.get_arch_list()),"
    " 'file': str(torch.__file__)}))"
)
# A bound for a child that hangs, far over the import's 0.9 to 2.2 s measured: a slow first
# import from a cold disk is not cut short.
TIMEOUT = 300.0
# The cache: one small JSON file beside the environment probe's (probe.cache_directory), FORMAT
# its shape, KEPT the most torches it remembers, the oldest dropped first.
NAME = "torch-build.json"
FORMAT = 1
KEPT = 8


@dataclass(frozen=True)
class Build:
    """torch's build as its child read it: its version ("2.14.1+cu130"), the CUDA it was built
    with ("13.0"; empty for a build without CUDA) and its build list ("sm_75", ..., "sm_120")."""

    torch: str
    cuda: str
    arches: tuple[str, ...]


def check() -> None:
    """Refuse, as a JobError naming the card, torch's version and CUDA and the way out, a card
    that torch's build carries no code for (memory.runs_on), before the model files are pulled
    or hashed and before torch is imported. Nothing where the card or the build is unread, said
    at debug; a build list that names no capability taken, said at WARNING."""
    card = memory.cuda_card()
    if card is None:
        logger.debug("torch's build not checked against the GPU: its driver named no card")
        return
    build = read()
    if build is None:
        return
    built = memory.built_for(build.arches)
    if not built:
        logger.warning(
            "torch %s names no compute capability it was built for (%r): taken as one that runs"
            " on the GPU",
            build.torch,
            build.arches,
        )
        return
    if memory.runs_on(build.arches, card.capability):
        return
    major, minor = card.capability
    with_cuda = f", built for CUDA {build.cuda}," if build.cuda else ""
    raise JobError(
        f"torch {build.torch}{with_cuda} carries code for {memory.capabilities_said(built)}, none"
        f" of which runs on this GPU ({card.name}, compute capability {major}.{minor}):"
        f" it needs torch built for {memory.cuda_wanted(built, card.capability)}, which seedvr2x's"
        " environment, locked to this torch, doesn't install. No model file was downloaded or read"
    )


def read() -> Build | None:
    """torch's build, from the cache where it holds this torch's, else from a child, its answer
    cached. None where it can't be read, said at debug."""
    key = distribution()
    if key is None:
        return _child()  # read, never cached
    path = probe.cache_directory() / NAME
    entries = _entries(path)
    digest = _digest(key)
    if digest in entries:
        build = entries[digest][1]
        logger.debug("torch's build list from the cache %s: %s", path, build)
        return build
    build = _child(key)
    if build is not None:
        entries[digest] = (key, build)
        _save(path, entries)
    return build


def distribution() -> dict[str, str] | None:
    """The key of the torch installed where this process imports it, read without importing it:
    its distribution's version, the SHA-256 of its RECORD's text and its location. None where
    torch has no distribution, or one without RECORD (nothing then cached), said at debug."""
    try:
        found = importlib.metadata.distribution("torch")
        record = found.read_text("RECORD")
    except (importlib.metadata.PackageNotFoundError, OSError, UnicodeDecodeError) as error:
        logger.debug("torch's distribution unread (%s): its build list is not cached", error)
        return None
    if record is None:
        logger.debug("torch's distribution has no RECORD: its build list is not cached")
        return None
    return {
        "version": str(found.version),
        "record_sha256": hashlib.sha256(record.encode("utf-8")).hexdigest(),
        "location": str(Path(str(found.locate_file(""))).resolve()),
    }


def _digest(key: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


def _child(key: dict[str, str] | None = None) -> Build | None:
    """torch's build as a child of this interpreter reads it (CHILD), its sys.path this process's
    (-P: no script directory before it), the card hidden from it; started with ends_with_us, as
    every ffmpeg is, so that a killed seedvr2x leaves none. None where it fails, times out, or
    answers of a torch other than `key`'s, said at debug."""
    # CUDA_VISIBLE_DEVICES=-1, an index CUDA can't take, hides every card under Linux's driver and
    # natively on Windows; an empty value hides them under Linux's alone, and natively showed the
    # RTX 5090 as an unset one does (impl-nat-1225, 2026-12-25).
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
    try:
        done = subprocess.run(
            [sys.executable, "-P", "-c", CHILD],
            capture_output=True,
            text=True,
            check=False,
            timeout=TIMEOUT,
            env=environment,
            creationflags=NEW_GROUP,
            preexec_fn=ends_with_us(),
        )
    except subprocess.TimeoutExpired:
        logger.debug("torch's build list unread: its child took over %.0f s", TIMEOUT)
        return None
    except (OSError, MediaError) as error:
        logger.debug("torch's build list unread: its child didn't start: %s", error)
        return None
    lines = done.stdout.strip().splitlines()
    if done.returncode != 0 or not lines:
        logger.debug(
            "torch's build list unread: its child ended with %d: %s",
            done.returncode,
            done.stderr.strip()[-2000:],
        )
        return None
    try:
        answer = cast("dict[str, Any]", json.loads(lines[-1]))
        build = Build(
            str(answer["torch"]), str(answer["cuda"]), tuple(str(each) for each in answer["arches"])
        )
        # The package directory, resolved, against the distribution's torch/ resolved: the file
        # resolved alone is uv's cache where the files are links, under no location.
        package = Path(str(answer["file"])).parent.resolve()
    except (ValueError, KeyError, TypeError) as error:
        logger.debug("torch's build list unread: its child's answer %r: %s", lines[-1], error)
        return None
    if key is not None and (
        build.torch != key["version"] or package != (Path(key["location"]) / "torch").resolve()
    ):
        logger.debug(
            "torch's build list unread: its child imported torch %s from %s, not %s from %s",
            build.torch,
            package,
            key["version"],
            key["location"],
        )
        return None
    logger.debug("torch's build list from its child: %s", build)
    return build


def _entries(path: Path) -> dict[str, tuple[dict[str, str], Build]]:
    """The cache's torches by their key's digest, each its key and its build; none where the file
    is missing, unreadable, of another format or damaged (said at debug: the child then runs, and
    its answer is written over it)."""
    try:
        document: object = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        logger.debug("torch's build cache %s unread: %s", path, error)
        return {}
    try:
        return _parsed(document)
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        logger.debug("torch's build cache %s is damaged, ignored: %r", path, error)
        return {}


def _parsed(document: object) -> dict[str, tuple[dict[str, str], Build]]:
    """The cache's document as _entries gives it; ValueError where it is not as _save writes it:
    a key whose digest isn't its own, a build whose version isn't its key's."""
    fields = cast("dict[str, Any]", document)
    if fields["format"] != FORMAT:
        raise ValueError(f"format {fields['format']!r}")
    found: dict[str, tuple[dict[str, str], Build]] = {}
    for digest, raw in cast("dict[str, Any]", fields["builds"]).items():
        entry = cast("dict[str, Any]", raw)
        key = {
            str(name): str(value) for name, value in cast("dict[str, Any]", entry["key"]).items()
        }
        torch, cuda, arches = entry["torch"], entry["cuda"], entry["arches"]
        if set(key) != {"version", "record_sha256", "location"} or _digest(key) != digest:
            raise ValueError(f"the key {key!r} under {digest}")
        if not (isinstance(torch, str) and isinstance(cuda, str) and isinstance(arches, list)):
            raise ValueError(f"the build of {digest}")
        listed = cast("list[Any]", arches)
        if torch != key["version"] or not all(isinstance(each, str) for each in listed):
            raise ValueError(f"the build of {digest}")
        found[digest] = (key, Build(torch, cuda, tuple(cast("list[str]", listed))))
    return found


def _save(path: Path, entries: dict[str, tuple[dict[str, str], Build]]) -> None:
    """Write the cache: a temporary file in its directory, then replaced over it, so that a reader
    sees the old file or the new, never half of one; the oldest torches beyond KEPT dropped. A
    directory that can't be written is said at debug: the next run asks the child again."""
    while len(entries) > KEPT:
        del entries[next(iter(entries))]
    document = {
        "format": FORMAT,
        "builds": {
            digest: {
                "key": key,
                "torch": build.torch,
                "cuda": build.cuda,
                "arches": list(build.arches),
            }
            for digest, (key, build) in entries.items()
        },
    }
    temporary: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, prefix=path.name + ".", delete=False
        ) as handle:
            temporary = Path(handle.name)
            json.dump(document, handle, indent=2)
        os.replace(temporary, path)
    except OSError as error:
        logger.debug("torch's build cache %s not written: %s", path, error)
        if temporary is not None:
            with contextlib.suppress(OSError):
                temporary.unlink()
