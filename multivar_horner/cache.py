"""location of the cached evaluation instructions (C files, compiled libraries and recipes)"""

import os
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

CACHE_DIR_ENV = "MULTIVAR_HORNER_CACHE_DIR"
APP_NAME = "multivar_horner"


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


@lru_cache(maxsize=None)
def _get_temporary_cache_dir() -> tempfile.TemporaryDirectory:
    """a private directory, which is being deleted when the process ends"""
    return tempfile.TemporaryDirectory(
        prefix=f"{APP_NAME}-", ignore_cleanup_errors=True
    )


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
        path = Path(custom).expanduser()
        path.mkdir(parents=True, exist_ok=True)
        return path

    try:
        path = _get_user_cache_dir()
        # the cached files are being executed: only the user should be able to change them
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        if os.access(path, os.W_OK | os.X_OK):
            return path
    except (OSError, RuntimeError):
        pass
    return Path(_get_temporary_cache_dir().name)
