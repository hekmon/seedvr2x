"""`files.reserve`: a new file's room reserved on its disk before it is mapped (DESIGN.md,
Pipeline, per shot, step 3, decided on 2026-12-01): fallocate(2) on Linux; where the filesystem
has none (EOPNOTSUPP) and is a Windows drive under WSL2, found by the descriptor's device in
/proc/self/mountinfo (`files.device_on_windows_drive`), the size set and kept where the file's
blocks then cover it, set back to 0 otherwise; posix_fallocate in every other case, as before; a
full disk refused at once in posix_fallocate's words.

On a stand-in libc (`files.fallocate`, the one seam), stand-in stat results and a stand-in
mountinfo; then a real file of the test's own directory, reserved and mapped. Windows reserves
its own way (the command line's media/files.allocate, tests/test_files.py)."""

import errno
import logging
import mmap
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from seedvr2x import files

POSIX = pytest.mark.skipif(sys.platform == "win32", reason="POSIX's reservation of a file's room")

# What /proc/self/mountinfo says (proc(5)), the device the third field: Linux's own disk as /, a
# Windows drive mounted by WSL2 (a 9p mount whose super options say aname=drvfs), one mounted by
# the older drvfs type, a FUSE filesystem (sshfs: no fallocate(2), its blocks made up from the
# size), a plain 9p share, and the Windows drive bound a second time elsewhere.
MOUNTINFO = r"""22 1 8:16 / / rw,relatime - ext4 /dev/sdd rw,discard
24 22 0:53 / /mnt/d rw,noatime - 9p D:\ rw,dirsync,aname=drvfs;path=D:\;uid=1000
26 22 0:54 / /mnt/old rw,noatime - drvfs E:\ rw,uid=1000
28 22 0:55 / /mnt/remote rw,nosuid - fuse.sshfs host:/ rw,user_id=1000
29 22 0:56 / /mnt/plain9p rw,noatime - 9p share rw,trans=virtio
30 22 0:53 /Video /srv/video rw,noatime - 9p D:\ rw,dirsync,aname=drvfs;path=D:\;uid=1000
"""
# The devices of those lines, and one of none.
EXT4, DRIVE, OLD_DRIVE, SSHFS, PLAIN_9P, NOWHERE = (
    (8 << 8) | 16,
    53,
    54,
    55,
    56,
    99,
)


class Text:
    """A mountinfo of the test's: `text`, or unreadable where None."""

    def __init__(self, text: str | None) -> None:
        self.text = text

    def read_text(self, **kwargs: Any) -> str:
        if self.text is None:
            raise PermissionError(errno.EACCES, "no")
        return self.text


class Calls:
    """The calls a reservation makes, each recorded in order: fallocate(2) answering `answer`,
    ftruncate, fstat giving the file's `device` and `blocks` blocks of 512 bytes,
    posix_fallocate; the mounts those of `mountinfo`."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        answer: int,
        blocks: int = 0,
        device: int = EXT4,
        mountinfo: str | None = MOUNTINFO,
    ) -> None:
        self.made: list[tuple[Any, ...]] = []
        monkeypatch.setattr(sys, "platform", "linux")

        def fallocate(descriptor: int, size: int) -> int:
            self.made.append(("fallocate", descriptor, size))
            return answer

        def ftruncate(descriptor: int, size: int) -> None:
            self.made.append(("ftruncate", descriptor, size))

        def fstat(descriptor: int) -> SimpleNamespace:
            self.made.append(("fstat", descriptor))
            return SimpleNamespace(st_blocks=blocks, st_dev=device)

        def posix_fallocate(descriptor: int, offset: int, length: int) -> None:
            self.made.append(("posix_fallocate", descriptor, offset, length))

        monkeypatch.setattr(files, "fallocate", fallocate)
        monkeypatch.setattr(files, "MOUNTINFO", Text(mountinfo))
        monkeypatch.setattr(os, "ftruncate", ftruncate)
        monkeypatch.setattr(os, "fstat", fstat)
        monkeypatch.setattr(os, "posix_fallocate", posix_fallocate, raising=False)


@pytest.fixture(autouse=True)
def nothing_said(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test's first writing of a file's room is its first said."""
    monkeypatch.setattr(files, "_WRITTEN", [])


def written_said(why: str) -> str:
    return f"a file's room on its disk is reserved by writing it, which takes longer: {why}"


def test_fallocate_reserves_the_room_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = Calls(monkeypatch, 0)
    files.reserve(7, 1 << 29)
    assert calls.made == [("fallocate", 7, 1 << 29)]


@POSIX
@pytest.mark.parametrize("device", [DRIVE, OLD_DRIVE])
def test_on_a_windows_drive_a_size_whose_blocks_cover_it_is_kept(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, device: int
) -> None:
    # A Windows drive under WSL2: fallocate(2) answers EOPNOTSUPP, and the size set takes its
    # blocks on the drive (st_blocks x 512 the size: alloc/results.md, 2026-12-01).
    size = (1 << 29) + 100
    calls = Calls(monkeypatch, errno.EOPNOTSUPP, blocks=-(-size // 512), device=device)
    with caplog.at_level(logging.DEBUG, logger="seedvr2x.files"):
        files.reserve(7, size)
    assert calls.made == [
        ("fallocate", 7, size),
        ("fstat", 7),
        ("ftruncate", 7, size),
        ("fstat", 7),
    ]
    assert [record.levelno for record in caplog.records] == [logging.DEBUG]
    assert "reserved by its size set: a Windows drive under WSL2" in caplog.messages[0]


@POSIX
def test_on_a_windows_drive_a_size_its_blocks_dont_cover_is_undone_then_written(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # The size set back to 0, then posix_fallocate as before, which writes the file from an
    # empty one; said once a process, at INFO.
    size = 1 << 20
    calls = Calls(monkeypatch, errno.EOPNOTSUPP, blocks=size // 512 - 1, device=DRIVE)
    with caplog.at_level(logging.INFO, logger="seedvr2x.files"):
        files.reserve(7, size)
        files.reserve(8, size)
    assert calls.made == [
        call
        for descriptor in (7, 8)
        for call in (
            ("fallocate", descriptor, size),
            ("fstat", descriptor),
            ("ftruncate", descriptor, size),
            ("fstat", descriptor),
            ("ftruncate", descriptor, 0),
            ("posix_fallocate", descriptor, 0, size),
        )
    ]
    assert caplog.messages == [
        written_said(
            "a Windows drive under WSL2 without fallocate(2), whose blocks counted didn't cover"
            " the size set"
        )
    ]


@POSIX
@pytest.mark.parametrize("device", [SSHFS, PLAIN_9P, EXT4])
def test_elsewhere_without_fallocate_glibcs_way_with_no_size_set(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, device: int
) -> None:
    # A filesystem without fallocate(2) that is no Windows drive, its blocks counted covering the
    # size whatever they hold (sshfs makes them up from the size): posix_fallocate at once, no
    # size set before it, said once a process at INFO.
    size = 1 << 20
    calls = Calls(monkeypatch, errno.EOPNOTSUPP, blocks=size // 512, device=device)
    with caplog.at_level(logging.INFO, logger="seedvr2x.files"):
        files.reserve(7, size)
        files.reserve(8, size)
    assert calls.made == [
        ("fallocate", 7, size),
        ("fstat", 7),
        ("posix_fallocate", 7, 0, size),
        ("fallocate", 8, size),
        ("fstat", 8),
        ("posix_fallocate", 8, 0, size),
    ]
    assert caplog.messages == [
        written_said("its filesystem has no fallocate(2), and is no Windows drive")
    ]


@POSIX
@pytest.mark.parametrize(
    ("mountinfo", "said"),
    [
        (MOUNTINFO, "device 0:99 is in no line of /proc/self/mountinfo"),
        (None, "mountinfo unreadable ([Errno 13] no): device 0:99 taken as on Linux's disk"),
    ],
)
def test_a_device_mountinfo_doesnt_name_is_no_windows_drive_said_at_debug(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mountinfo: str | None,
    said: str,
) -> None:
    size = 1 << 20
    calls = Calls(
        monkeypatch, errno.EOPNOTSUPP, blocks=size // 512, device=NOWHERE, mountinfo=mountinfo
    )
    with caplog.at_level(logging.DEBUG, logger="seedvr2x.files"):
        files.reserve(7, size)
    assert calls.made == [("fallocate", 7, size), ("fstat", 7), ("posix_fallocate", 7, 0, size)]
    assert said in caplog.messages[0]
    assert [record.levelno for record in caplog.records] == [logging.DEBUG, logging.INFO]


@POSIX
def test_a_device_is_found_by_its_major_and_minor() -> None:
    # The same parse as on_windows_drive's (its own tests are the command line's,
    # tests/test_compile_cli.py, through planner.on_windows_drive, the same object): a bound
    # second mount of the drive is the drive; a device of no line, None; minor and major apart.
    assert files.device_on_windows_drive(DRIVE, MOUNTINFO) is True
    assert files.device_on_windows_drive(OLD_DRIVE, MOUNTINFO) is True
    assert files.device_on_windows_drive(EXT4, MOUNTINFO) is False
    assert files.device_on_windows_drive(SSHFS, MOUNTINFO) is False
    assert files.device_on_windows_drive(PLAIN_9P, MOUNTINFO) is False
    assert files.device_on_windows_drive(NOWHERE, MOUNTINFO) is None
    assert files.device_on_windows_drive(53 << 8, MOUNTINFO) is None
    assert files.device_on_windows_drive(DRIVE, "garbage\n\n - \n") is None


def test_a_full_disk_is_refused_at_once_in_posix_fallocates_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = Calls(monkeypatch, errno.ENOSPC)
    with pytest.raises(OSError) as refused:
        files.reserve(7, 1 << 40)
    assert calls.made == [("fallocate", 7, 1 << 40)]
    # os.posix_fallocate's error: its errno and the system's words for it.
    assert (refused.value.errno, refused.value.strerror) == (
        errno.ENOSPC,
        os.strerror(errno.ENOSPC),
    )
    assert str(refused.value) == f"[Errno {errno.ENOSPC}] {os.strerror(errno.ENOSPC)}"


@pytest.mark.parametrize("answer", [errno.EINTR, errno.EINVAL, errno.ENOSYS, errno.EFBIG])
def test_any_other_refusal_goes_to_posix_fallocate(
    monkeypatch: pytest.MonkeyPatch, answer: int
) -> None:
    calls = Calls(monkeypatch, answer, device=DRIVE)
    files.reserve(7, 4096)
    assert calls.made == [("fallocate", 7, 4096), ("posix_fallocate", 7, 0, 4096)]


def test_elsewhere_than_linux_posix_fallocate_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = Calls(monkeypatch, 0)
    monkeypatch.setattr(sys, "platform", "darwin")
    files.reserve(7, 4096)
    assert calls.made == [("posix_fallocate", 7, 0, 4096)]
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(OSError, match="Windows reserves a file's room its own way"):
        files.reserve(7, 4096)
    assert calls.made == [("posix_fallocate", 7, 0, 4096)]


@POSIX
def test_the_seam_gives_fallocates_errno() -> None:
    # A descriptor that is no file, kept open so that no other file takes its number: fallocate(2)
    # on a pipe, its own ESPIPE, read from libc's errno.
    read, write = os.pipe()
    try:
        assert files.fallocate(write, 4096) == errno.ESPIPE
    finally:
        os.close(read)
        os.close(write)


@POSIX
def test_a_real_file_is_reserved_and_mapped(tmp_path: Path) -> None:
    # The test's own directory, on whatever filesystem it runs (ext4 on Linux's disk, which has
    # fallocate(2); a Windows drive, which takes the size set): the size given and its blocks
    # counted, nothing written; then mapped and written through the mapping, as the scratch and
    # the kept frames are.
    size = (5 << 20) + 3
    path = tmp_path / "scratch"
    with path.open("x+b") as file:
        files.reserve(file.fileno(), size)
        status = os.fstat(file.fileno())
        assert status.st_size == size
        if sys.platform == "linux":
            assert status.st_blocks * 512 >= size
        mapping = mmap.mmap(file.fileno(), size)
    assert mapping[:16] == bytes(16) and mapping[-16:] == bytes(16)
    mapping[-3:] = b"end"
    mapping.close()
    assert path.read_bytes()[-3:] == b"end" and path.stat().st_size == size
