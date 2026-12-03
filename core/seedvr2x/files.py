"""What the library says and checks of a file: its SHA-256, by which the models and the inputs are
identified (DESIGN.md, Pause and resume), its size as the logs say it before a long read, and a
new file's room reserved on its disk before it is mapped (`reserve`). The library's (DESIGN.md,
Repository and apps), plain Python: the pull hashes and says the model files with them, the
command line's inputs and outputs likewise (media/files.py has the rest: the files written whole,
Windows' reservation), and the command line's and the nodes' scratch files are reserved by it;
and whether a path or a device lies on a Windows drive under WSL2 (on_windows_drive, which the
command line's planner names for the compile cache, and device_on_windows_drive)."""

import ctypes
import errno
import hashlib
import logging
import os
import re
import sys
from pathlib import Path, PurePosixPath

logger = logging.getLogger(__name__)

# Under it, a size is said in MiB (size_said): 0.1 GiB.
TINY = 2**30 // 10

# The mounts of this process (proc(5)), where a Windows drive under WSL2 is found by its type.
MOUNTINFO = Path("/proc/self/mountinfo")


def size_said(count: int, places: int = 1) -> str:
    """A size as the logs say it before a long read: "16.5 GiB" to `places` decimals, and "41 MiB"
    under 0.1 GiB, where "0.0 GiB" says nothing (decided on 2026-10-29); "12 KiB" under 1 MiB."""
    if count < 2**20:
        return f"{count / 2**10:.0f} KiB"
    if count < TINY:
        return f"{count / 2**20:.0f} MiB"
    return f"{count / 2**30:.{places}f} GiB"


def sha256(path: Path) -> str:
    """The SHA-256 of a file's content, in hex: models and inputs are identified by their content
    (DESIGN.md, Pause and resume)."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def reserve(descriptor: int, size: int) -> None:
    """Give the new, empty file of `descriptor` its `size` bytes on its disk now, so that a full
    disk fails here, an OSError, rather than later as a fault on a page of its mapping (DESIGN.md,
    Pipeline, per shot, step 3, decided on 2026-12-01). POSIX's: Windows reserves a file's room
    its own way (the command line's media/files.allocate; the nodes' mapping sets the end there).

    On Linux, fallocate(2) itself, which reserves the blocks without writing them. Where the
    filesystem has none (EOPNOTSUPP) and is a Windows drive under WSL2 (drvfs, found by the
    descriptor's device in /proc/self/mountinfo: device_on_windows_drive), the file's size is set,
    and kept where the blocks the file then counts cover it (st_blocks, of 512 bytes): there the
    size set reserved the room on the drive at once, 0.0007 s for 512 MiB, Windows' free space
    down by as much, where glibc's posix_fallocate writes the file, 17.5 s (the RTX 5090's
    machine, 2026-12-01); where they don't, the size is set back to 0 and posix_fallocate taken.
    Any other filesystem without fallocate(2) takes posix_fallocate at once, no size set before
    it: there the blocks counted may be made up from the size (a FUSE filesystem's), and glibc's
    emulation, writing a byte a block, reserves the room where it can. posix_fallocate on any
    other refusal but a full disk, as before. A full disk (ENOSPC) is the OSError posix_fallocate
    gives, its errno and its words. Elsewhere than Linux, posix_fallocate."""
    if sys.platform == "win32":
        raise OSError(errno.ENOTSUP, "Windows reserves a file's room its own way")
    if sys.platform == "linux":
        error = fallocate(descriptor, size)
        if error == 0:
            return
        if error == errno.ENOSPC:
            raise OSError(error, os.strerror(error))
        if error == errno.EOPNOTSUPP:
            if _set_on_a_windows_drive(descriptor, size):
                return
        else:
            logger.debug(
                "fallocate(2) refused a file of %d bytes (%s): posix_fallocate instead",
                size,
                os.strerror(error),
            )
    os.posix_fallocate(descriptor, 0, size)


def _set_on_a_windows_drive(descriptor: int, size: int) -> bool:
    """Whether the file of `descriptor`, whose filesystem has no fallocate(2), had its room
    reserved by its size set (reserve): on a Windows drive under WSL2 alone, the size kept where
    the blocks then counted cover it. False with the size as it was, 0, and the writing said once,
    so that posix_fallocate takes it."""
    if sys.platform == "win32":
        return False
    if not device_on_windows_drive(os.fstat(descriptor).st_dev):
        _say_written("its filesystem has no fallocate(2), and is no Windows drive")
        return False
    os.ftruncate(descriptor, size)
    if os.fstat(descriptor).st_blocks * 512 >= size:
        logger.debug(
            "a file of %d bytes reserved by its size set: a Windows drive under WSL2, which has"
            " no fallocate(2) and counts the blocks the size took",
            size,
        )
        return True
    os.ftruncate(descriptor, 0)
    _say_written(
        "a Windows drive under WSL2 without fallocate(2), whose blocks counted didn't cover the"
        " size set"
    )
    return False


def _escaped(field: str) -> str:
    """A mountinfo field with its octal escapes (\\040 for a space) undone (proc(5))."""
    return re.sub(r"\\([0-7]{3})", lambda found: chr(int(found.group(1), 8)), field)


def _mounts(mountinfo: str | None, what: object) -> list[tuple[PurePosixPath, str, bool]] | None:
    """Each mount of /proc/self/mountinfo (or the text given): its mount point, its device
    ("major:minor") and whether it is a Windows drive under WSL2 (a 9p mount whose super options
    say "aname=drvfs", or a drvfs one). None where the file can't be read, said at debug with
    `what`, then taken as on Linux's disk; lines that are no mount passed over."""
    if mountinfo is None:
        try:
            mountinfo = MOUNTINFO.read_text(encoding="utf-8", errors="replace")
        except OSError as error:
            logger.debug("mountinfo unreadable (%s): %s taken as on Linux's disk", error, what)
            return None
    mounts: list[tuple[PurePosixPath, str, bool]] = []
    for line in mountinfo.splitlines():
        head, separator, tail = line.partition(" - ")
        fields, rest = head.split(), tail.split()
        # Device is the third field, mount point the fifth; after the separator: fstype, source,
        # super options.
        if not separator or len(fields) < 5 or len(rest) < 3:
            continue
        # WSL2 writes the options as "aname=drvfs;path=C:\;uid=1000,...": split at both.
        drive = rest[0] == "drvfs" or (
            rest[0] == "9p" and "aname=drvfs" in re.split(r"[,;]", rest[2])
        )
        mounts.append((PurePosixPath(_escaped(fields[4])), fields[2], drive))
    return mounts


def on_windows_drive(path: Path, mountinfo: str | None = None) -> bool:
    """Whether `path` lies on a Windows drive under WSL2: the longest mount point that is a
    prefix of its resolved path, in /proc/self/mountinfo (or the text given), is a 9p mount whose
    super options say "aname=drvfs", or a drvfs one. Never fails the run: an unreadable
    mountinfo says no, with the reason at debug, so that the figures are Linux's disk's
    (DESIGN.md, Memory planner, --compile, decided on 2026-10-30; the ruling of baton 3,
    2026-10-30). The command line's planner names it for the compile cache."""
    mounts = _mounts(mountinfo, path)
    if mounts is None:
        return False
    try:
        where = PurePosixPath(path.resolve())
    except (OSError, RuntimeError) as error:
        logger.debug("%s not resolved (%s): taken as on Linux's disk", path, error)
        return False
    best: tuple[int, bool] | None = None
    for mount, _, drive in mounts:
        if mount != where and mount not in where.parents:
            continue
        if best is None or len(mount.parts) >= best[0]:
            best = (len(mount.parts), drive)
    return best is not None and best[1]


def device_on_windows_drive(device: int, mountinfo: str | None = None) -> bool | None:
    """Whether the filesystem of `device` (a stat's st_dev) is a Windows drive under WSL2, by the
    mounts of /proc/self/mountinfo (or the text given) whose device, major:minor, is its, read as
    on_windows_drive reads them: for a file known by its descriptor alone, whose name may be gone
    (reserve). None where no line has that device, or the file can't be read, each said at debug:
    no Windows drive."""
    if sys.platform == "win32":
        return None
    wanted = f"{os.major(device)}:{os.minor(device)}"
    mounts = _mounts(mountinfo, f"device {wanted}")
    if mounts is None:
        return None
    found = [drive for _, number, drive in mounts if number == wanted]
    if not found:
        logger.debug(
            "device %s is in no line of /proc/self/mountinfo: taken for no Windows drive", wanted
        )
        return None
    return any(found)


# Whether the writing of a reserved file's room was said: once a process, at INFO, since every
# shot's scratch and kept frames would say it again.
_WRITTEN: list[str] = []


def _say_written(why: str) -> None:
    if not _WRITTEN:
        _WRITTEN.append(why)
        logger.info(
            "a file's room on its disk is reserved by writing it, which takes longer: %s", why
        )


# libc, loaded once for fallocate(2); None until the first reservation.
_LIBC: list[ctypes.CDLL] = []


def fallocate(descriptor: int, size: int) -> int:
    """Linux's fallocate(2) on the file of `descriptor`, mode 0 (the blocks of bytes 0 to `size`
    reserved and the size extended to it), through libc: 0 once done, else its errno. The one
    seam to libc the tests replace."""
    if not _LIBC:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.fallocate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64]
        libc.fallocate.restype = ctypes.c_int
        _LIBC.append(libc)
    if _LIBC[0].fallocate(descriptor, 0, 0, size) == 0:
        return 0
    return ctypes.get_errno()
