import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from multivar_horner import HornerMultivarPolynomial, cache
from multivar_horner.cache import CACHE_DIR_ENV, get_cache_dir

ARGS = ([2.0, 3.0], [[0], [2]])


@pytest.fixture
def home(monkeypatch, tmp_path):
    """default settings with an empty home directory"""
    path = tmp_path / "home"
    path.mkdir()
    for name in (CACHE_DIR_ENV, "XDG_CACHE_HOME", "LOCALAPPDATA"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(Path, "home", lambda: path)
    return path


@pytest.mark.parametrize(
    "platform, expected",
    [
        ("linux", ".cache/multivar_horner"),
        ("darwin", "Library/Caches/multivar_horner"),
        ("win32", "AppData/Local/multivar_horner/Cache"),
    ],
)
def test_default_directory(platform, expected, home, monkeypatch):
    monkeypatch.setattr(sys, "platform", platform)
    assert get_cache_dir() == home / expected
    assert (home / expected).is_dir()


@pytest.mark.parametrize(
    "platform, variable, expected",
    [
        ("linux", "XDG_CACHE_HOME", "multivar_horner"),
        ("win32", "LOCALAPPDATA", "multivar_horner/Cache"),
    ],
)
def test_platform_variables(platform, variable, expected, home, monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setenv(variable, str(tmp_path / "custom"))
    assert get_cache_dir() == tmp_path / "custom" / expected


def test_relative_xdg_directory_is_ignored(home, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", "relative")
    assert get_cache_dir() == home / ".cache" / "multivar_horner"


def test_environment_variable_has_precedence(home, monkeypatch, tmp_path):
    directory = tmp_path / "new" / "cache"
    monkeypatch.setenv(CACHE_DIR_ENV, str(directory))
    poly = HornerMultivarPolynomial(*ARGS, rectify_input=True, store_numpy_recipe=True)
    assert poly.recipe_file.parent == directory
    # no temporary files are left
    assert list(directory.iterdir()) == [poly.recipe_file]
    assert list(home.iterdir()) == []


def test_invalid_environment_variable_raises(monkeypatch, tmp_path):
    file = tmp_path / "file"
    file.touch()
    monkeypatch.setenv(CACHE_DIR_ENV, str(file))
    with pytest.raises(OSError):
        get_cache_dir()


@pytest.mark.parametrize("problem", ["no home", "not creatable", "read-only"])
def test_fallback_to_temporary_directory(problem, home, monkeypatch):
    if problem == "no home":

        def unknown_home():
            raise RuntimeError("Could not determine home directory.")

        monkeypatch.setattr(Path, "home", unknown_home)
    elif problem == "not creatable":
        # NOTE: also not possible for root
        home.rmdir()
        home.touch()
    else:
        # permissions do not apply to root
        monkeypatch.setattr(cache.os, "access", lambda *args: False)

    directory = get_cache_dir()
    assert not directory.is_relative_to(home)
    assert get_cache_dir() == directory
    poly = HornerMultivarPolynomial(*ARGS, rectify_input=True)
    assert poly(np.array([4.0])) == 50.0
    assert poly.c_file.parent == directory


def test_deleted_directory_is_created_again(monkeypatch, tmp_path):
    directory = tmp_path / "cache"
    monkeypatch.setenv(CACHE_DIR_ENV, str(directory))
    get_cache_dir().rmdir()
    poly = HornerMultivarPolynomial(*ARGS, rectify_input=True)
    assert poly(np.array([4.0])) == 50.0


def test_import_does_not_create_the_directory(tmp_path):
    directory = tmp_path / "cache"
    subprocess.run(
        [sys.executable, "-c", "import multivar_horner"],
        check=True,
        env={**os.environ, CACHE_DIR_ENV: str(directory)},
    )
    assert not directory.exists()
