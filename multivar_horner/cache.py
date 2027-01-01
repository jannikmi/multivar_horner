"""location of the cached evaluation instructions (C files, compiled libraries and recipes)"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

CACHE_DIR_ENV = "MULTIVAR_HORNER_CACHE_DIR"
APP_NAME = "multivar_horner"

# process id -> path and owner of the temporary directory
_temporary_dirs: dict[int, tuple[Path, int]] = {}


def _get_user_cache_dir() -> Path:
    """
    :return: the directory for cached files of the current user, following the conventions of the platform
    :raises RuntimeError: if the home directory is unknown
    """
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = (
            Path(local_app_data)
            if local_app_data
            else Path.home() / "AppData" / "Local"
        )
        return base / APP_NAME / "Cache"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / APP_NAME
    xdg_cache_home = Path(os.environ.get("XDG_CACHE_HOME", ""))
    # NOTE: relative paths must be ignored according to the XDG specification
    base = xdg_cache_home if xdg_cache_home.is_absolute() else Path.home() / ".cache"
    return base / APP_NAME


def _get_temporary_cache_dir() -> Path:
    """
    :return: a private directory of this process, which is being deleted when the process ends
    """
    pid = os.getpid()
    entry = _temporary_dirs.get(pid)
    if entry is not None:
        path, owner = entry
        try:
            # another user could have created a directory with the same name after a deletion
            if path.lstat().st_uid == owner:
                return path
        except FileNotFoundError:
            pass  # e.g. deleted by a cleanup of old temporary files
        _temporary_dirs.pop(pid, None)

    path = Path(tempfile.mkdtemp(prefix=f"{APP_NAME}-")).absolute()
    # NOTE: rarely required -> do not import it together with the package
    from multiprocessing.util import Finalize

    # In contrast to `atexit` this also works in the worker processes of `multiprocessing` (Python 3.12).
    # Has no effect in forked processes, which must not delete the directory of their parent
    Finalize(
        None,
        shutil.rmtree,
        args=(path,),
        kwargs={"ignore_errors": True},
        exitpriority=-100,
    )
    # NOTE: all threads must use the same directory
    return _temporary_dirs.setdefault(pid, (path, path.lstat().st_uid))[0]


def _can_load_library(path: Path) -> bool:
    # Windows keeps a loaded DLL locked past the directory finalizer.
    if sys.platform != "win32" or not _temporary_dirs:
        return True
    entry = _temporary_dirs.get(os.getpid())
    return entry is None or path.parent != entry[0]


def get_cache_dir() -> Path:
    """
    NOTE: the directory is not being remembered, because it could be deleted at any time

    :return: the existing directory for storing evaluation instructions:
        the one given by the environment variable, or else the cache directory of the user.
        A temporary directory if the latter is not writable
    :raises OSError: if the directory given by the environment variable can not be created
    """
    custom = os.environ.get(CACHE_DIR_ENV)
    if custom:
        # NOTE: must not be writable, it could contain all required files already
        # NOTE: must be absolute. Libraries given without a directory are being searched in the system directories
        path = Path(custom).expanduser().absolute()
        if not path.is_dir():  # faster than always trying to create it
            path.mkdir(parents=True, exist_ok=True)
        return path

    try:
        path = _get_user_cache_dir()
        # the cached files are being executed: only the user should be able to change them
        if not path.is_dir():
            path.mkdir(mode=0o700, parents=True, exist_ok=True)
        if os.access(path, os.W_OK | os.X_OK):
            return path
    except (OSError, RuntimeError):
        pass
    return _get_temporary_cache_dir()
