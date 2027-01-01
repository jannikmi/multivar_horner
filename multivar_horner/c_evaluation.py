import ctypes
import os
import platform
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from multivar_horner.classes.factorisation_data import Factors, Node
from multivar_horner.classes.factorisation_processing import (
    Addresses,
    assign_addresses,
    compile_tree,
    get_root_address,
)
from multivar_horner.constants import ID_ADD

if os.name == "nt":
    COMPILED_C_ENDING = ".dll"
else:
    COMPILED_C_ENDING = ".so"

DOUBLE = "double"
# array for evaluation results of both scalar and monomial factors
FACTORS = "f"
COEFFS = "c"
EVAL_FCT = "eval"
# evaluates one or multiple polynomials sharing the same exponents at multiple query points
EVAL_MANY_FCT = "eval_many"
# contain the actual instructions
# NOTE: must be static. calls of exported functions could be redirected to a function of another library
EVAL_FACTORS_FCT = "eval_factors"
EVAL_TREE_FCT = "eval_tree"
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
    :return: the definitions of the functions evaluating a single polynomial at a single point
        and one or multiple polynomials at all query points

    NOTE: evaluating the tree overwrites the coefficients -> restore them in ``buffer`` for every polynomial.
    The buffer is provided by the caller, because large arrays do not fit on the stack.
    """
    return (
        f"{DOUBLE} {EVAL_FCT}({DOUBLE} x[{nr_dims}], {DOUBLE} {COEFFS}[{nr_coeffs}])"
        "{\n"
        f"{DOUBLE} {FACTORS}[{nr_factors}];\n"
        f"{EVAL_FACTORS_FCT}(x, {FACTORS});\n"
        f"return {EVAL_TREE_FCT}({FACTORS}, {COEFFS});\n"
        "}\n"
        f"void {EVAL_MANY_FCT}(const {DOUBLE} *x, const {DOUBLE} *coeffs, "
        f"{DOUBLE} *buffer, {DOUBLE} *out, size_t nr_points, size_t nr_polys)"
        "{\n"
        f"{DOUBLE} {FACTORS}[{nr_factors}];\n"
        # NOTE: older compilers do not allow declarations inside of the for statement
        "size_t i;\n"
        "size_t j;\n"
        "for (i = 0; i < nr_points; i++) {\n"
        f"{EVAL_FACTORS_FCT}(x + i * {nr_dims}, {FACTORS});\n"
        "for (j = 0; j < nr_polys; j++) {\n"
        f"memcpy(buffer, coeffs + j * {nr_coeffs}, {nr_coeffs} * sizeof({DOUBLE}));\n"
        f"out[i * nr_polys + j] = {EVAL_TREE_FCT}({FACTORS}, buffer);\n"
        "}\n"
        "}\n"
        "}\n"
    )


def get_factor_instructions(factors: Factors, addresses: Addresses) -> tuple[str, int]:
    """
    Returns:
        the C instructions for computing the values of all factors and the amount of multiplications
    """
    instr = ""
    num_ops = 0
    # NOTE: the scalar factors must be computed first, because the monomial factors depend on them
    for scalar in factors.scalar_factors:
        value = f"x[{scalar.dimension}]"
        if scalar.exponent == 2:
            value = f"{value}*{value}"
        elif scalar.exponent > 2:
            value = f"pow({value},{scalar.exponent})"
        instr += f"{FACTORS}[{addresses[scalar]}] = {value};\n"
        # count exponentiations as exponent-1 multiplications
        num_ops += scalar.exponent - 1
    for monomial in factors.monomial_factors:
        target = f"{FACTORS}[{addresses[monomial]}]"
        first, *others = (addresses[scalar] for scalar in monomial.scalar_factors)
        instr += f"{target} = {FACTORS}[{first}];\n"
        for source in others:
            instr += f"{target} *= {FACTORS}[{source}];\n"
        num_ops += len(others)
    return instr, num_ops


def get_tree_instructions(tree: Node, addresses: Addresses) -> tuple[str, int]:
    """
    Returns:
        the C instructions for evaluating the factorisation tree and the amount of multiplications
    """
    lines = []
    num_ops = 0
    for target, source, operation in compile_tree(tree, addresses):
        if operation == ID_ADD:
            lines.append(f"{COEFFS}[{target}] += {COEFFS}[{source}];\n")
        else:
            lines.append(f"{COEFFS}[{target}] *= {FACTORS}[{source}];\n")
            num_ops += 1
    return "".join(lines), num_ops


def write_c_file(
    nr_coeffs: int,
    nr_dims: int,
    path_out: Path,
    factorisation: tuple[Node, Factors],
    verbose: bool = False,
    *,
    source_required: bool = True,
) -> int:
    tree, factors = factorisation
    # ATTENTION: different from the addresses used in the recipes!
    addresses = assign_addresses(factors, first_address=0)
    # NOTE: arrays of length 0 are not allowed in C
    nr_factors = max(1, len(addresses))
    factor_instr, num_factor_ops = get_factor_instructions(factors, addresses)
    tree_instr, num_tree_ops = get_tree_instructions(tree, addresses)
    # count and return the required amount of multiplications
    num_ops = num_factor_ops + num_tree_ops
    # return the entry of the coefficient array corresponding to the root node of the factorisation tree
    root_idx = get_root_address(tree)

    instr = "#include <math.h>\n#include <stddef.h>\n#include <string.h>\n"
    instr += (
        f"static void {EVAL_FACTORS_FCT}(const {DOUBLE} *x, {DOUBLE} *{FACTORS})"
        f"{{\n{factor_instr}}}\n"
        # NOTE: without `__restrict__` the compiler must assume that writing the coefficients changes the factors.
        # The keyword `restrict` is not available in older C standards.
        f"static {DOUBLE} {EVAL_TREE_FCT}(const {DOUBLE} *__restrict__ {FACTORS}, {DOUBLE} *__restrict__ {COEFFS})"
        f"{{\n{tree_instr}return {COEFFS}[{root_idx}];\n}}\n"
    )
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


def compile_c_file(compiler: str, path_in: Path, path_out: Path) -> None:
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
        # On Windows, replacing a DLL already loaded by another process fails
        # with PermissionError. rename() reports an existing destination instead.
        try:
            temporary_output.rename(path_out)
        except FileExistsError:
            # Another compiler published the same cache entry first.
            if not path_out.is_file():
                raise
