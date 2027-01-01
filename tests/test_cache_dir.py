import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from multivar_horner import HornerMultivarPolynomial, cache, helpers_fcts_numba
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


def test_relative_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(CACHE_DIR_ENV, ".")
    assert get_cache_dir().is_absolute()
    poly = HornerMultivarPolynomial(*ARGS, rectify_input=True)
    assert poly(np.array([4.0])) == 50.0
    assert poly.c_file.parent == tmp_path


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX permissions")
def test_default_directory_is_private(home):
    assert stat.S_IMODE(get_cache_dir().stat().st_mode) == 0o700


def test_incomplete_recipes_are_never_visible(monkeypatch, tmp_path):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    write_bytes = Path.write_bytes

    def interrupted_write(path, data):
        write_bytes(path, data[: len(data) // 2])
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_bytes", interrupted_write)
        with pytest.raises(KeyboardInterrupt):
            HornerMultivarPolynomial(*ARGS, rectify_input=True, store_numpy_recipe=True)
    assert list(tmp_path.iterdir()) == []


@pytest.fixture
def temporary_dir(home, monkeypatch):
    monkeypatch.setattr(cache.os, "access", lambda *args: False)
    return get_cache_dir()


def test_deleted_temporary_directory_is_replaced(temporary_dir):
    x = np.array([4.0])
    unused = HornerMultivarPolynomial(*ARGS, rectify_input=True)
    shutil.rmtree(temporary_dir)
    assert unused(x) == 50.0
    assert HornerMultivarPolynomial(*ARGS, rectify_input=True)(x) == 50.0
    assert get_cache_dir() != temporary_dir


def test_temporary_cache_is_deleted_after_evaluation(tmp_path):
    # The parent can check cleanup only after the interpreter has exited.
    script = """
import os
import pickle
import sys
import numpy as np
from multivar_horner import HornerMultivarPolynomial
from multivar_horner.cache import CACHE_DIR_ENV, get_cache_dir

directory = get_cache_dir()
args = ([2., 3.], [[0], [2]])
p = HornerMultivarPolynomial(*args, rectify_input=True)
assert p(np.array([4.])) == 50.
assert p._use_c_eval == (sys.platform != "win32")
assert p.c_file_compiled.exists() == p._use_c_eval

# Use different exponents so that no recipe is cached for the forced case.
forced = HornerMultivarPolynomial([2., 3.], [[0], [3]], store_c_instr=True)
assert forced.c_file_compiled.is_file()
assert np.array_equal(forced(np.array([[0.], [4.]])), [2., 194.])
assert not hasattr(forced, "factorisation")

os.environ[CACHE_DIR_ENV] = sys.argv[1]
explicit = HornerMultivarPolynomial([2., 3.], [[0], [1]])
assert explicit(np.array([4.])) == 14.
assert explicit._use_c_eval
if sys.platform == "win32":
    del os.environ[CACHE_DIR_ENV]
    loaded = pickle.loads(pickle.dumps(explicit))
    assert loaded(np.array([4.])) == 14.
    assert not hasattr(loaded, "factorisation")
print(directory)
"""
    file = tmp_path / "file"
    file.touch()
    env = dict(
        os.environ,
        HOME=str(file),
        XDG_CACHE_HOME=str(file),
        LOCALAPPDATA=str(file),
        TMPDIR=str(tmp_path),
    )
    env.pop(CACHE_DIR_ENV, None)
    explicit = tmp_path / "multivar_horner-explicit"
    output = subprocess.check_output(
        [sys.executable, "-c", script, str(explicit)], env=env, text=True
    )
    directory = Path(output.strip())
    assert directory.parent == tmp_path
    assert not directory.exists()
    assert explicit.is_dir()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork()")
def test_forked_process_keeps_directory_of_parent(tmp_path):
    # use another process, since pytest must not be forked
    script = """
import os, sys
from multivar_horner.cache import get_cache_dir
directory = get_cache_dir()
pid = os.fork()
if pid == 0:
    print(get_cache_dir(), flush=True)
    sys.exit()  # runs the exit handlers
os.waitpid(pid, 0)
assert directory.is_dir()
assert get_cache_dir() == directory
print(directory)
"""
    check_directories_are_deleted(script, tmp_path)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork()")
def test_directory_of_worker_process_is_deleted(tmp_path):
    script = """
import multiprocessing, tempfile
from multivar_horner.cache import get_cache_dir
unrelated = tempfile.TemporaryDirectory()
process = multiprocessing.get_context("fork").Process(
    target=lambda: print(get_cache_dir(), flush=True)
)
process.start()
process.join()
print(get_cache_dir())
"""
    check_directories_are_deleted(script, tmp_path)


def check_directories_are_deleted(script, tmp_path):
    """the script must print the different temporary directories of two processes"""
    file = tmp_path / "file"
    file.touch()  # the default directory can not be created
    env = {**os.environ, "HOME": str(file), "XDG_CACHE_HOME": str(file)}
    env.pop(CACHE_DIR_ENV)
    process = subprocess.run(
        [sys.executable, "-c", script], check=True, env=env, stdout=subprocess.PIPE
    )
    directories = process.stdout.decode().split()
    assert len(set(directories)) == 2
    assert not any(Path(directory).exists() for directory in directories)


@pytest.mark.parametrize("num_points", [None, 2])
def test_library_which_can_not_be_loaded(num_points, monkeypatch, tmp_path):
    """e.g. compiled for another C library, or stored in a file system mounted with noexec"""
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    poly = HornerMultivarPolynomial(*ARGS, rectify_input=True)
    poly.c_file_compiled.write_bytes(b"incompatible library")
    x = np.array([4.0]) if num_points is None else np.full((num_points, 1), 4.0)
    assert np.all(poly(x) == 50.0)
    assert not poly._use_c_eval


@pytest.mark.skipif(not helpers_fcts_numba.using_numba, reason="requires Numba")
def test_import_without_writable_numba_cache():
    # NOTE: permissions do not apply to root
    script = """
from numba.core import caching
caching.CacheImpl._locator_classes = []
from multivar_horner import helpers_fcts_numba
assert helpers_fcts_numba.count_num_ops_naive.nopython_signatures
"""
    subprocess.run([sys.executable, "-c", script], check=True)
