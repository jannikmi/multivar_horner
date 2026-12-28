import subprocess

import numpy as np
import pytest

from multivar_horner import HornerMultivarPolynomial, c_evaluation
from multivar_horner.classes import horner_poly


@pytest.mark.parametrize("source_only", [False, True], ids=["compiled", "source"])
@pytest.mark.parametrize(
    "args, ops, value",
    [
        (([2.0, 3.0], [[0], [2]]), 4, 50.0),
        (([3.0], [[0]]), 0, 3.0),
    ],
    ids=["quadratic", "constant"],
)
def test_c_cache_restores_num_ops(args, ops, value, source_only, monkeypatch, tmp_path):
    monkeypatch.setattr(horner_poly, "PATH2CACHE", tmp_path)
    fresh = HornerMultivarPolynomial(*args, rectify_input=True, store_c_instr=True)
    assert fresh.num_ops == ops
    if source_only:
        fresh.c_file_compiled.unlink()
    else:
        monkeypatch.setenv("PATH", str(tmp_path))

    def unexpected_factorisation(self):
        pytest.fail("cached C instructions should not require factorisation")

    monkeypatch.setattr(
        HornerMultivarPolynomial, "_compute_factorisation", unexpected_factorisation
    )
    reused = HornerMultivarPolynomial(
        *args, rectify_input=True, compute_representation=True
    )
    assert reused.use_c_eval
    assert reused.num_ops == ops
    assert str(reused).startswith(f"[#ops={ops}]")
    assert reused(np.array([4.0])) == value


@pytest.mark.parametrize("source", ["legacy", "missing"])
def test_native_cache_recovers_missing_num_ops(source, monkeypatch, tmp_path):
    monkeypatch.setattr(horner_poly, "PATH2CACHE", tmp_path)
    args = ([2.0, 3.0], [[0], [2]])
    fresh = HornerMultivarPolynomial(*args, rectify_input=True, store_c_instr=True)
    if source == "legacy":
        instructions = fresh.get_c_instructions()
        fresh.c_file.write_text(instructions[instructions.index("#include") :])
    else:
        fresh.c_file.unlink()

    monkeypatch.setenv("PATH", str(tmp_path))
    reused = HornerMultivarPolynomial(*args, rectify_input=True, store_c_instr=True)
    assert reused.num_ops == fresh.num_ops > 0
    assert reused(np.array([4.0])) == 50.0


def test_unwritable_c_source_only_blocks_new_compilation(monkeypatch, tmp_path):
    monkeypatch.setattr(horner_poly, "PATH2CACHE", tmp_path)
    args = ([2.0, 3.0], [[0], [2]])
    fresh = HornerMultivarPolynomial(*args, rectify_input=True, store_c_instr=True)
    # A directory at the source path prevents replacement even when running as root.
    fresh.c_file.unlink()
    fresh.c_file.mkdir()
    reused = HornerMultivarPolynomial(*args, rectify_input=True, store_c_instr=True)
    assert reused.num_ops == fresh.num_ops > 0

    fresh.c_file_compiled.unlink()
    with pytest.raises(OSError):
        HornerMultivarPolynomial(*args, rectify_input=True, store_c_instr=True)


def test_unsaved_num_ops_is_only_computed_once(monkeypatch, tmp_path):
    monkeypatch.setattr(horner_poly, "PATH2CACHE", tmp_path)
    args = ([2.0, 3.0], [[0], [2]])
    fresh = HornerMultivarPolynomial(*args, rectify_input=True, store_c_instr=True)
    # A directory at the source path prevents replacement even when running as root.
    fresh.c_file.unlink()
    fresh.c_file.mkdir()
    HornerMultivarPolynomial(*args, rectify_input=True, store_c_instr=True)

    def unexpected_factorisation(self):
        pytest.fail("the operation count should not be computed again")

    monkeypatch.setattr(
        HornerMultivarPolynomial, "_compute_factorisation", unexpected_factorisation
    )
    reused = HornerMultivarPolynomial(*args, rectify_input=True, store_c_instr=True)
    assert reused.num_ops == fresh.num_ops > 0
    assert reused(np.array([4.0])) == 50.0


def test_native_cache_ignores_legacy_and_foreign_libraries(monkeypatch, tmp_path):
    monkeypatch.setattr(horner_poly, "PATH2CACHE", tmp_path)
    poly = HornerMultivarPolynomial(
        [2.0, 3.0], [[0], [2]], rectify_input=True, store_numpy_recipe=True
    )
    legacy = tmp_path / poly.get_c_file_name(c_evaluation.COMPILED_C_ENDING)
    legacy.write_bytes(b"incompatible legacy library")
    native = poly.c_file_compiled
    with monkeypatch.context() as patch:
        patch.setattr(c_evaluation.platform, "machine", lambda: "foreign-architecture")
        foreign = poly.c_file_compiled
        foreign.write_bytes(b"incompatible foreign library")
    assert native != foreign
    poly._compile_c_file()
    assert poly._eval_c(np.array([4.0])) == 50.0
    assert legacy.read_bytes() == b"incompatible legacy library"
    assert foreign.read_bytes() == b"incompatible foreign library"
    # A second instance can reuse the native cache without a compiler.
    monkeypatch.setattr(horner_poly, "get_compiler", lambda: pytest.fail("cache miss"))
    reused = HornerMultivarPolynomial([2.0, 3.0], [[0], [2]], rectify_input=True)
    assert reused.use_c_eval
    assert reused(np.array([4.0])) == 50.0


@pytest.mark.parametrize(
    "system,machine", [("Darwin", "arm64"), ("Darwin", "x86_64"), ("Linux", "aarch64")]
)
def test_compiler_targets_process_architecture(system, machine, monkeypatch, tmp_path):
    monkeypatch.setattr(c_evaluation.platform, "system", lambda: system)
    monkeypatch.setattr(c_evaluation.platform, "machine", lambda: machine)

    def compile_stub(cmd, **kwargs):
        assert kwargs["check"]
        if system == "Darwin":
            assert cmd[-2:] == ["-arch", machine]
        else:
            assert "-arch" not in cmd
        from pathlib import Path

        Path(cmd[cmd.index("-o") + 1]).write_bytes(b"compiled")

    monkeypatch.setattr(c_evaluation.subprocess, "run", compile_stub)
    output = tmp_path / "evaluation.so"
    c_evaluation.compile_c_file("cc", tmp_path / "evaluation.c", output)
    assert output.read_bytes() == b"compiled"


def test_compiler_failure_does_not_publish_partial_library(monkeypatch, tmp_path):
    def fail(cmd, **kwargs):
        from pathlib import Path

        Path(cmd[cmd.index("-o") + 1]).write_bytes(b"partial")
        raise subprocess.CalledProcessError(1, cmd, stderr="unsupported architecture")

    monkeypatch.setattr(c_evaluation.subprocess, "run", fail)
    output = tmp_path / "evaluation.so"
    with pytest.raises(ValueError, match="unsupported architecture"):
        c_evaluation.compile_c_file("cc", tmp_path / "evaluation.c", output)
    assert not output.exists()
    assert list(tmp_path.iterdir()) == []
