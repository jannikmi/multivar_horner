import ctypes
import os
import platform
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Tuple

from multivar_horner.classes.factorisation import BasePolynomialNode
from multivar_horner.classes.helpers import FactorContainer

if os.name == "nt":
    COMPILED_C_ENDING = ".dll"
else:
    COMPILED_C_ENDING = ".so"

DOUBLE = "double"
# array for evaluation results of both scalar and monomial factors
FACTORS = "f"
COEFFS = "c"
EVAL_FCT = "eval"
# evaluates multiple query points with a single call
EVAL_MANY_FCT = "eval_many"
# evaluates multiple polynomials sharing the same exponents at one or multiple points
EVAL_MULTI_FCT = "eval_multi"
EVAL_MULTI_MANY_FCT = "eval_multi_many"
EVAL_FACTORS_FCT = "eval_factors"
EVAL_TREE_FCT = "eval_tree"
# contains the actual instructions
# NOTE: must be static. calls of exported functions could be redirected to a function of another library
EVAL_POINT_FCT = "eval_point"
C_TYPE_DOUBLE = ctypes.c_double
# NOTE: higher levels take longer to compile without speeding up the evaluation.
OPTIMISATION_LEVEL = "-O1"
# The optimisation must not change the results:
# do not fuse multiplications and additions, do not replace calls of `pow()`
COMPILER_FLAGS = (OPTIMISATION_LEVEL, "-ffp-contract=off", "-fno-builtin-pow")


def compiled_cache_tag() -> str:
    """Identify the platform, process architecture and optimisation of native evaluators."""
    pointer_bits = ctypes.sizeof(ctypes.c_void_p) * 8
    return (
        f"{platform.system()}-{platform.machine()}-{pointer_bits}{OPTIMISATION_LEVEL}"
    )


def read_c_num_ops(path: Path) -> int | None:
    """Read the operation count without loading the full evaluator source."""
    try:
        with path.open("rb") as c_file:
            header = c_file.readline(64)
    except OSError:
        return None
    match = re.fullmatch(rb"// num_ops: ([0-9]+)\r?\n", header)
    return int(match[1]) if match else None


def get_exported_functions(nr_coeffs: int, nr_dims: int, nr_factors: int) -> str:
    """
    :return: the definitions of the functions evaluating a single point, multiple
        points, and/or multiple polynomials sharing the same exponents

    NOTE: evaluating a point overwrites the coefficients -> restore them in ``buffer`` for every point/polynomial.
    The buffer is provided by the caller, because large arrays do not fit on the stack.
    """
    if nr_factors > 0:
        eval_multi_body = (
            f"{DOUBLE} {FACTORS}[{nr_factors}] = {{0.0}};\n"
            "size_t j;\n"
            f"{EVAL_FACTORS_FCT}(x, {FACTORS});\n"
            "for (j = 0; j < nr_polys; j++) {\n"
            f"memcpy(buffer, coeffs + j * {nr_coeffs}, {nr_coeffs} * sizeof({DOUBLE}));\n"
            f"out[j] = {EVAL_TREE_FCT}({FACTORS}, buffer);\n"
            "}\n"
        )
        eval_multi_many_body = (
            f"{DOUBLE} {FACTORS}[{nr_factors}];\n"
            "size_t i;\n"
            "size_t j;\n"
            "for (i = 0; i < nr_points; i++) {\n"
            f"memset({FACTORS}, 0, sizeof({FACTORS}));\n"
            f"{EVAL_FACTORS_FCT}(x + i * {nr_dims}, {FACTORS});\n"
            "for (j = 0; j < nr_polys; j++) {\n"
            f"memcpy(buffer, coeffs + j * {nr_coeffs}, {nr_coeffs} * sizeof({DOUBLE}));\n"
            f"out[i * nr_polys + j] = {EVAL_TREE_FCT}({FACTORS}, buffer);\n"
            "}\n"
            "}\n"
        )
    else:
        eval_multi_body = (
            "size_t j;\n"
            "for (j = 0; j < nr_polys; j++) {\n"
            f"memcpy(buffer, coeffs + j * {nr_coeffs}, {nr_coeffs} * sizeof({DOUBLE}));\n"
            f"out[j] = {EVAL_TREE_FCT}(buffer);\n"
            "}\n"
        )
        eval_multi_many_body = (
            "size_t i;\n"
            "size_t j;\n"
            "for (i = 0; i < nr_points; i++) {\n"
            "for (j = 0; j < nr_polys; j++) {\n"
            f"memcpy(buffer, coeffs + j * {nr_coeffs}, {nr_coeffs} * sizeof({DOUBLE}));\n"
            f"out[i * nr_polys + j] = {EVAL_TREE_FCT}(buffer);\n"
            "}\n"
            "}\n"
        )
    return (
        f"{DOUBLE} {EVAL_FCT}({DOUBLE} x[{nr_dims}], {DOUBLE} {COEFFS}[{nr_coeffs}])"
        "{\n"
        f"return {EVAL_POINT_FCT}(x, {COEFFS});\n"
        "}\n"
        f"void {EVAL_MANY_FCT}(const {DOUBLE} *x, const {DOUBLE} *coeffs, "
        f"{DOUBLE} *buffer, {DOUBLE} *out, size_t nr_points)"
        "{\n"
        # NOTE: older compilers do not allow declarations inside of the for statement
        "size_t i;\n"
        "for (i = 0; i < nr_points; i++) {\n"
        f"memcpy(buffer, coeffs, {nr_coeffs} * sizeof({DOUBLE}));\n"
        f"out[i] = {EVAL_POINT_FCT}(({DOUBLE} *)x + i * {nr_dims}, buffer);\n"
        "}\n"
        "}\n"
        f"void {EVAL_MULTI_FCT}(const {DOUBLE} *x, const {DOUBLE} *coeffs, "
        f"{DOUBLE} *buffer, {DOUBLE} *out, size_t nr_polys)"
        "{\n"
        f"{eval_multi_body}"
        "}\n"
        f"void {EVAL_MULTI_MANY_FCT}(const {DOUBLE} *x, const {DOUBLE} *coeffs, "
        f"{DOUBLE} *buffer, {DOUBLE} *out, size_t nr_points, size_t nr_polys)"
        "{\n"
        f"{eval_multi_many_body}"
        "}\n"
    )


def write_c_file(
    nr_coeffs: int,
    nr_dims: int,
    path_out: Path,
    factorisation: Tuple[BasePolynomialNode, FactorContainer],
    verbose: bool = False,
    *,
    source_required: bool = True,
) -> int:
    tree, factor_container = factorisation

    # count and return the required amount of multiplications
    num_ops = 0

    instr = "#include <math.h>\n#include <stddef.h>\n#include <string.h>\n"
    # NOTE: the order of computing the values is important: scalar factors, monomial factors, tree
    scalars = factor_container.scalar_factors
    monomials = factor_container.monomial_factors
    nr_factors = len(factor_container)

    factor_instr = ""
    idx: int = 0
    # set the index of each factor in order to remember it for later reference
    # ATTENTION: different from the ones used in the recipes!
    for idx, scalar in enumerate(scalars):
        scalar.value_idx = idx
        factor_instr += scalar.get_instructions(FACTORS)
        num_ops += scalar.num_ops
    for monomial in monomials:
        idx += 1
        monomial.value_idx = idx
        monomial.factorisation_idxs = [f.value_idx for f in monomial.scalar_factors]
        factor_instr += monomial.get_instructions(FACTORS)
        num_ops += monomial.num_ops

    # compile the instructions for evaluating the Horner factorisation tree
    tree_instr = tree.get_instructions(COEFFS, FACTORS)
    num_ops += tree.num_ops
    # return the entry of the coefficient array corresponding to the root node of the factorisation tree
    root_idx = tree.value_idx

    func_def = f"static {DOUBLE} {EVAL_POINT_FCT}({DOUBLE} x[{nr_dims}], {DOUBLE} {COEFFS}[{nr_coeffs}])"
    if nr_factors > 0:
        factors_def = f"static void {EVAL_FACTORS_FCT}(const {DOUBLE} x[{nr_dims}], {DOUBLE} {FACTORS}[{nr_factors}])"
        # NOTE: without `__restrict__` the compiler must assume that writing the coefficients changes the factors.
        # The keyword `restrict` is not available in older C standards.
        tree_def = f"static {DOUBLE} {EVAL_TREE_FCT}(const {DOUBLE} *__restrict__ {FACTORS}, {DOUBLE} *__restrict__ {COEFFS})"
        instr += f"{factors_def};\n{tree_def};\n{func_def};\n"
        instr += f"{factors_def}{{\n{factor_instr}}}\n"
        instr += f"{tree_def}{{\n{tree_instr}return {COEFFS}[{root_idx}];\n}}\n"
        instr += (
            f"{func_def}{{\n"
            f"{DOUBLE} {FACTORS}[{nr_factors}] = {{0.0}};\n"
            f"{EVAL_FACTORS_FCT}(x, {FACTORS});\n"
            f"return {EVAL_TREE_FCT}({FACTORS}, {COEFFS});\n"
            "}\n"
        )
    else:
        tree_def = f"static {DOUBLE} {EVAL_TREE_FCT}({DOUBLE} {COEFFS}[{nr_coeffs}])"
        instr += f"{tree_def};\n{func_def};\n"
        instr += f"{tree_def}{{\n{tree_instr}return {COEFFS}[{root_idx}];\n}}\n"
        instr += f"{func_def}{{\nreturn {EVAL_TREE_FCT}({COEFFS});\n}}\n"

    instr += get_exported_functions(nr_coeffs, nr_dims, nr_factors)
    if verbose:
        print(f"writing in file {path_out}")
    try:
        # Publish the header and instructions together, as for compiled libraries.
        with tempfile.TemporaryDirectory(dir=path_out.parent) as temporary_dir:
            source = Path(temporary_dir) / path_out.name
            source.write_text(f"// num_ops: {num_ops}\n{instr}", encoding="ascii")
            source.replace(path_out)
    except OSError:
        # A cached library can still be used if its source cache is read-only.
        if source_required:
            raise
    return num_ops


def get_compiler() -> str:
    compiler = "gcc"
    if shutil.which(compiler) is None:
        compiler = "cc"
        if shutil.which(compiler) is None:
            raise ValueError("compiler (`gcc` or `cc`) not present. install one first.")
    return compiler


def compile_c_file(compiler: str, path_in: Path, path_out: Path):
    # Publish only complete, successfully compiled libraries to the cache.
    with tempfile.TemporaryDirectory(dir=path_out.parent) as temporary_dir:
        temporary_output = Path(temporary_dir) / path_out.name
        cmd = [compiler, *COMPILER_FLAGS, "-shared", "-fPIC"]
        cmd.extend(["-o", str(temporary_output), str(path_in)])
        if platform.system() == "Darwin":
            # A compiler installed under Rosetta can default to x86_64 even
            # when Python runs natively on Apple Silicon (and vice versa).
            cmd.extend(["-arch", platform.machine()])
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            raise ValueError(f"C compilation failed: {exc.stderr}") from exc
        if not temporary_output.exists():
            raise ValueError(f"expected compiled file missing: {temporary_output}")
        temporary_output.replace(path_out)
