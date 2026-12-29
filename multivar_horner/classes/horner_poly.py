import ctypes
import hashlib
import pickle
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Literal,
    Optional,
    Self,
    Tuple,
    Type,
    Union,
    cast,
)

import numpy as np

from multivar_horner import c_evaluation
from multivar_horner.c_evaluation import (
    COMPILED_C_ENDING,
    compile_c_file,
    get_compiler,
    write_c_file,
)
from multivar_horner.cache import get_cache_dir
from multivar_horner.classes.abstract_poly import AbstractPolynomial
from multivar_horner.classes.factorisation_data import Factors, Node
from multivar_horner.classes.factorisation_processing import (
    assign_addresses,
    collect_factors,
    compile_factors,
    compile_tree,
    get_representation,
    get_root_address,
)
from multivar_horner.classes.heuristic_factorisation import find_heuristic_factorisation
from multivar_horner.classes.optimal_factorisation import find_optimal_factorisation
from multivar_horner.classes.stable_factorisation import (
    _find_stable_factorisation_from_weights,
    compute_monomial_weights,
    validate_input_scale,
)
from multivar_horner.constants import (
    COMPLEX_DTYPE,
    DEFAULT_COEFF_FMT_STR,
    DEFAULT_FACTOR_FMT_STR,
    FLOAT_DTYPE,
    UINT_DTYPE,
)
from multivar_horner.typing_aliases import (
    Coefficients,
    ComplexQueryPoint,
    Exponents,
    QueryPoint,
)
from multivar_horner.helper_fcts import (
    drop_single_axes,
    join_representations,
    rectify_query_point,
    to_numba_compatible,
    validate_query_point,
)
from multivar_horner.helpers_fcts_numba import (
    eval_recipe,
    eval_recipe_many,
)


# the state of objects with __slots__: (__dict__, slots)
SlotState = Tuple[Optional[Dict[str, Any]], Dict[str, Any]]


class HornerMultivarPolynomial(AbstractPolynomial):
    """a representation of a multivariate polynomial using Horner factorisation

    after computing the factorised representation of the polynomial,
    the instructions required for evaluation are being compiled and stored.
    The default format is C instructions.
    When there is no C compiler installed, the fallback option is encoding the required instructions
    in numpy arrays (here referred to as "recipes"),
    which can be processed by (``numba``) just in time compiled functions.

    Example:
        Evaluate ``p(x) = 5 + x_1^3 x_2 + 2 x_1^2 x_3 + 3 x_1 x_2 x_3``:

        >>> from multivar_horner import HornerMultivarPolynomial
        >>> coefficients = [5.0, 1.0, 2.0, 3.0]
        >>> exponents = [[0, 0, 0], [3, 1, 0], [2, 0, 1], [1, 1, 1]]
        >>> p = HornerMultivarPolynomial(coefficients, exponents)
        >>> print(p([-2.0, 3.0, 1.0]))
        -29.0
        >>> p([[-2.0, 3.0, 1.0], [1.0, 1.0, 1.0]])
        array([-29.,  11.])

    Args:
        coefficients: list or ndarray of numbers with shape (N,) or (N,1)
            representing the coefficients of the monomials
            or with shape (N,k) representing k polynomials which share the same exponents (one column per polynomial)
            NOTE: coefficients with value 0 and 1 are allowed and will not affect the internal representation,
            because coefficients must be replaceable
        exponents: list or ndarray of non negative integers with shape (N,m)
            representing the exponents of the monomials
            where m is the number of dimensions (self.dim),
            the ordering corresponds to the ordering of the coefficients, every exponent row has to be unique!
        rectify_input: bool, default=True
            whether to convert coefficients and exponents into compatible numpy arrays.
            The N coefficients of a single polynomial can then have any shape, e.g. (N,).
            With ``False`` the coefficients must be an ndarray of dtype ``float64`` with shape (N,1) or (N,k)
            and the exponents an ndarray of dtype ``uint32``. Otherwise an error is raised
        compute_representation: bool, default=False
            whether to compute a string representation of the polynomial
            NOTE: requires computing the factorisation, even if cached evaluation instructions exist
        verbose: bool, default=False
            whether to print status statements

        keep_tree: whether the factorisation tree object should be kept in memory after finishing factorisation
            NOTE: requires computing the factorisation, even if cached evaluation instructions exist
        store_c_instr: whether a C file with all required evaluation instructions
            should be created under any circumstances.
            By default the class will use C based evaluation, but skip if no compiler (``gcc``/``cc``) is installed.
        store_numpy_recipe: whether a pickle file with all required evaluation instructions
            in the custom ``numpy+numba`` format should be created under any circumstances.
            By default the class will use C based evaluation and only use this evaluation format as fallback.
        coeff_fmt_str: the format of the coefficients in the string representation
        factor_fmt_str: the format of the factors in the string representation

    Attributes:
        num_monomials: the amount of coefficients/monomials N of the polynomial
        num_polynomials: the amount of polynomials k sharing the same exponents (= columns of the coefficients)
        dim: the dimensionality m of the polynomial
            NOTE: the polynomial needs not to actually depend on all m dimensions
        unused_variables: the indices of the dimensions the polynomial does not depend on
            ATTENTION: counting starts with 0 (= columns of the exponents),
            in contrast to ``get_partial_derivative()``, which starts with 1
        num_ops: the amount of multiplications required to evaluate the polynomial in this representation
            (:math:`x^e` counts as e-1 multiplications, additions are not counted)
        representation: a human readable string visualising the polynomial representation

        total_degree: the usual notion of degree for a polynomial.
            = the maximum sum of exponents in any of its monomials
            = the maximum l_1-norm of the exponent vectors of all monomials
            in contrast to 1D polynomials, different concepts of degrees exist for polynomials in multiple dimensions.
            following the naming in [1] L. Trefethen, “Multivariate polynomial approximation in the hypercube”,
            Proceedings of the American Mathematical Society, vol. 145, no. 11, pp. 4837–4844, 2017.
        euclidean_degree: the maximum l_2-norm of the exponent vectors of all monomials.
            NOTE: this is not in general an integer
        maximal_degree: the largest exponent in any of its monomials
            = the maximum l_infinity-norm of the exponent vectors of all monomials

        factorisation: a tuple of factorisation_tree and factor_container. s. below
        factorisation_tree: the recursive data structure representing the factorisation
            (only if keep_tree=True)
        factor_container: the object containing all (unique) factors of the factorisation (only if keep_tree=True)

    Raises:
        TypeError: if coefficients or exponents are not real numbers,
            or do not have the required type with ``rectify_input=False``
        ValueError: if coefficients or exponents do not have the required shape or
            do not fulfill the other requirements
    """

    # __slots__ declared in parents are available in child classes. However, child subclasses will get a __dict__
    # and __weakref__ unless they also define __slots__ (which should only contain names of any additional slots).
    __slots__ = [
        "factorisation",
        "_root_value_idx",
        "_value_array_length",
        "keep_tree",
        "_use_c_eval",
        "_recipe",
        "_c_eval_fct",
        "_c_eval_many_fct",
        "_ctype_x",
        "_ctype_coeff",
    ]

    factorisation: Tuple[Node, Factors]
    keep_tree: bool
    _root_value_idx: int
    _value_array_length: int
    _use_c_eval: bool
    _recipe: Tuple[np.ndarray, ...]
    _c_eval_fct: Callable
    _c_eval_many_fct: Callable
    _ctype_x: Type[ctypes.Array]
    _ctype_coeff: Type[ctypes.Array]
    # declared in the parent class, but assigned here as well
    num_ops: int
    representation: str

    # finds a factorisation for the given exponents
    find_factorisation: Callable[[np.ndarray], Node] = staticmethod(
        find_heuristic_factorisation
    )
    # distinguishes the cache files of classes which find different factorisations
    _cache_file_tag: str = ""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "find_factorisation" in cls.__dict__ and "_cache_file_tag" not in vars(cls):
            # do not reuse the cached instructions of other classes
            name = f"{cls.__module__}.{cls.__qualname__}"
            cls._cache_file_tag = f"_{hashlib.sha256(name.encode()).hexdigest()[:16]}"

    # FIXME: creates duplicate entries in Sphinx autodoc
    def __init__(
        self,
        coefficients: Coefficients,
        exponents: Exponents,
        *,
        rectify_input: bool = True,
        compute_representation: bool = False,
        verbose: bool = False,
        keep_tree: bool = False,
        store_c_instr: bool = False,
        store_numpy_recipe: bool = False,
        coeff_fmt_str: str = DEFAULT_COEFF_FMT_STR,
        factor_fmt_str: str = DEFAULT_FACTOR_FMT_STR,
    ) -> None:
        super().__init__(
            coefficients, exponents, rectify_input, compute_representation, verbose
        )
        self.keep_tree = keep_tree
        self._set_ctypes()
        self._init_factorisation_state()

        if self.keep_tree or self.compute_representation:
            # the cached evaluation instructions do not include the factorisation
            # NOTE: must happen first, because the properties belonging to a cached recipe
            # (e.g. root_value_idx) have to take precedence
            self._compute_factorisation()
        self._configure_evaluation(store_c_instr, store_numpy_recipe)
        self.compute_string_representation(
            coeff_fmt_str=coeff_fmt_str, factor_fmt_str=factor_fmt_str
        )

        if not self.keep_tree:
            try:
                del self.factorisation
            except AttributeError:
                pass

    def _set_ctypes(self) -> None:
        double = c_evaluation.C_TYPE_DOUBLE
        self._ctype_x = double * self.dim
        self._ctype_coeff = double * self.num_monomials

    def __getstate__(self) -> SlotState:
        """exclude the ctypes objects, since they can neither be pickled nor copied"""
        instance_dict, slots = cast(SlotState, super().__getstate__())
        for name in (
            "_ctype_x",
            "_ctype_coeff",
            "_c_eval_fct",
            "_c_eval_many_fct",
        ):
            slots.pop(name, None)
        return instance_dict, slots

    def __setstate__(self, state: SlotState) -> None:
        instance_dict, slots = state
        for name, value in {**(instance_dict or {}), **slots}.items():
            setattr(self, name, value)
        # NOTE: the C function is being loaded on demand
        self._set_ctypes()

    def _configure_evaluation(
        self,
        store_c_instr: bool = False,
        store_numpy_recipe: bool = False,
    ) -> None:
        self._use_c_eval = True
        if store_c_instr:
            # force storing a C file
            self._compile_c_file()
        if store_numpy_recipe:
            # force storing the numpy+Numba recipe
            self._compile_recipes()

        if not (store_c_instr or store_numpy_recipe):
            # by default use faster C evaluation -> compile C file
            # if the compilers are not installed this will raise a `ValueError`
            try:
                self._compile_c_file()
            except ValueError as exc:
                self._print(exc)
                # if C compilation does not work, use recipe (numpy+Numba based) evaluation as a fallback
                self._use_c_eval = False
                self._compile_recipes()

    def _compute_factorisation(self) -> None:
        # do not compute the factorisation when it is already present
        try:
            self.factorisation
            self._print("factorisation already exists.")
            return
        except AttributeError:
            pass

        self._print("computing factorisation...")
        tree = self.find_factorisation(self.exponents)
        factors = collect_factors(tree)
        self.factorisation = (tree, factors)
        if hasattr(self, "_recipe"):
            # the recipe may belong to a different factorisation, e.g. if it has been cached by another version
            # -> keep the properties required for its evaluation
            return
        self._root_value_idx = get_root_address(tree)
        # NOTE: only the factors appearing in the factorisation require an address
        # (e.g. the polynomial must not actually depend on all variables)
        self._value_array_length = (
            self.num_monomials
            + len(factors.scalar_factors)
            + len(factors.monomial_factors)
        )

    @property
    def factorisation_tree(self) -> Node:
        return self.factorisation[0]

    @property
    def factor_container(self) -> Factors:
        return self.factorisation[1]

    def compute_string_representation(
        self,
        *,
        coeff_fmt_str: str = DEFAULT_COEFF_FMT_STR,
        factor_fmt_str: str = DEFAULT_FACTOR_FMT_STR,
    ) -> str:
        repre = f"[#ops={self.num_ops}] p(x)"
        if not self.compute_representation:
            self.representation = repre
            return repre
        try:
            tree = self.factorisation_tree
        except AttributeError:
            pass  # the factorisation has not been kept (keep_tree=False)
        else:
            coefficients = self._get_coefficient_matrix()
            parts = [
                get_representation(
                    tree, [coeff_fmt_str.format(c) for c in column], factor_fmt_str
                )
                for column in coefficients.T
            ]
            repre += " = " + join_representations(parts)
            # exponentiation with 1 won't cause an operation in this representation
            # but are present in the string representation due to string formatting restrictions
            # -> they should not be displayed (misleading)
            # NOTE: must not match the beginning of larger exponents, e.g. x^12
            repre = re.sub(r"\^1(?!\d)", "", repre)
        self.representation = repre
        return self.representation

    def _compile_recipes(self) -> None:
        """encode all instructions needed for evaluating the polynomial in 'recipes'

        recipes are represented as numpy ndarrays (cf. assembler instructions)

        -> acquire a data structure representing the factorisation tree
        -> avoid recursion and function call overhead during evaluation
        -> enables the use of jit compiled functions

        the factor container must now contain all unique factors used in the chosen factorisation
        during evaluation of a polynomial the values of all the factors are needed at least once
        -> compute the values of all factors once and store them
        -> store a pointer to the computed value for every factor ('value index' = address in the value array)
        this is required for compiling evaluation instructions depending on the factor values
        monomial factors exist only if their value is required during the evaluation of the parent polynomial
        scalar factors exist only if their value is required during the evaluation of existing monomial factors
        (scalar factors can be 'standalone' factors as well)
        -> values must not be overwritten (reusing addresses), because they might be needed again by another factor
        -> (without further optimisation) each factor requires its own space in the value array

        """
        # reuse pickled recipe if present
        try:
            self._load_recipe()
            return
        except ValueError:
            self._print("recipe does not exist yet.")
            pass

        # for compiling the recipes the factorisation must be computed first
        self._compute_factorisation()
        tree, factors = self.factorisation
        # the values of the factors are being stored after the coefficients
        addresses = assign_addresses(factors, first_address=self.num_monomials)
        copy_recipe, scalar_recipe, monomial_recipe = compile_factors(
            factors, addresses
        )
        # compile the recipe for evaluating the Horner factorisation tree
        tree_instructions = compile_tree(tree, addresses)
        tree_recipe = [(target, source) for target, source, _ in tree_instructions]
        tree_ops = [operation for _, _, operation in tree_instructions]
        # convert the recipes into the data types expected by the jit compiled functions
        # and store them
        # IMPORTANT: strict ordering required!
        self._recipe = (
            np.array(copy_recipe, dtype=UINT_DTYPE).reshape((-1, 2)),
            np.array(scalar_recipe, dtype=UINT_DTYPE).reshape((-1, 3)),
            np.array(monomial_recipe, dtype=UINT_DTYPE).reshape((-1, 3)),
            np.array(tree_recipe, dtype=UINT_DTYPE).reshape((-1, 2)),
            np.array(tree_ops, dtype=bool),
        )
        self.num_ops = self._count_recipe_multiplications()
        self._pickle_recipe()

    def _count_recipe_multiplications(self) -> int:
        _, scalar_recipe, monomial_recipe, _, tree_ops = self._recipe
        # NOTE: count exponentiations as exponent-1 multiplications, e.g. x^3 <-> 2 operations
        num_exponentiation_ops = int(np.sum(scalar_recipe[:, 2])) - len(scalar_recipe)
        # every 0/False encodes a multiplication, every 1/True an addition
        num_tree_ops = len(tree_ops) - int(np.count_nonzero(tree_ops))
        return num_exponentiation_ops + len(monomial_recipe) + num_tree_ops

    def _pickle_recipe(self) -> None:
        path = self.recipe_file
        self._print(f'storing recipe in file "{path}"')
        pickle_obj = (
            self._recipe,
            self.num_ops,
            self._value_array_length,
            self._root_value_idx,
        )
        # other processes must never read incomplete files
        with tempfile.TemporaryDirectory(dir=path.parent) as temporary_dir:
            temporary_file = Path(temporary_dir) / path.name
            temporary_file.write_bytes(pickle.dumps(pickle_obj))
            temporary_file.replace(path)

    def _load_recipe(self) -> None:
        path = self.recipe_file
        if not path.exists():
            raise ValueError("recipe pickle file does not exist.")
        self._print(f'loading recipe from file "{path}"')
        with open(path, "rb") as f:
            pickle_obj = pickle.load(f)
        (
            self._recipe,
            self.num_ops,
            self._value_array_length,
            self._root_value_idx,
        ) = pickle_obj

    def eval(
        self, x: QueryPoint, *, rectify_input: bool = True
    ) -> Union[float, np.ndarray]:
        """computes the value of the polynomial at query point x

        either uses C  or numpy+Numba evaluation

        Args:
            x: list or ndarray with shape = [self.dim] representing the query point
                or with shape = [num_points, self.dim] representing multiple query points
            rectify_input: whether to convert x into a compatible numpy array.
                With ``False`` x must be an ndarray of dtype ``float64``

        Returns:
             the value of the polynomial at point x
             or an ndarray with shape [num_points] in the case of multiple query points.
             With k > 1 polynomials (= columns of the coefficients) an ndarray with shape [k]
             or [num_points, k] respectively

        Raises:
            TypeError: if x does not consist of real numbers
            ValueError: if x does not have the shape ``[self.dim]`` or ``[num_points, self.dim]``
        """
        if rectify_input:
            x = rectify_query_point(x)

        # use numpy+Numba recipe evaluation as fallback
        # input type and shape should always be validated.
        #   otherwise the numba jit compiled functions may fail with cryptic error messages
        x_arr = validate_query_point(x, self.dim)

        if self._use_c_eval:
            try:
                self._ensure_compiled()
            except ValueError as exc:
                self._print(exc)
                self._use_c_eval = False
            else:
                return self._eval_c(x_arr)

        return self._eval_recipe(x_arr, dtype=FLOAT_DTYPE)

    def eval_complex(
        self, x: ComplexQueryPoint, *, rectify_input: bool = True
    ) -> Union[complex, np.ndarray]:
        """computes the value of the polynomial at a complex query point x

        Args:
            x: list or ndarray with shape = [self.dim] representing the complex query point
                or with shape = [num_points, self.dim] representing multiple query points
            rectify_input: whether to convert x into a compatible numpy array.
                With ``False`` x must be an ndarray of dtype ``complex128``

        Returns:
             the complex value of the polynomial at point x
             or an ndarray with shape [num_points] in the case of multiple query points.
             With k > 1 polynomials (= columns of the coefficients) an ndarray with shape [k]
             or [num_points, k] respectively

        Raises:
            TypeError: if x does not consist of numbers
            ValueError: if x does not have the shape ``[self.dim]`` or ``[num_points, self.dim]``
        """
        if rectify_input:
            x = rectify_query_point(x, dtype=COMPLEX_DTYPE)
        x_arr = validate_query_point(x, self.dim, dtype=COMPLEX_DTYPE)
        return self._eval_recipe(x_arr, dtype=COMPLEX_DTYPE)

    def _eval_recipe(self, x: np.ndarray, dtype: Type[np.generic]) -> Any:
        """computes the value of the polynomial at one or multiple query points x

        makes use of fast ``Numba`` just in time compiled functions
        """
        try:
            recipe = self._recipe
        except AttributeError:  # the recipe has not been compiled yet
            self._compile_recipes()
            recipe = self._recipe

        x = to_numba_compatible(x)
        value_array = np.empty(self._value_array_length, dtype=dtype)
        coefficients = self._get_coefficient_matrix()
        if x.ndim == 1 and coefficients.shape[1] == 1:
            # the coefficients are being stored at the beginning of the value array
            value_array[: self.num_monomials] = coefficients[:, 0]
            return eval_recipe(x, value_array, *recipe, self._root_value_idx)

        # NOTE: gapless rows for faster copying
        coefficients_t = to_numba_compatible(
            np.ascontiguousarray(coefficients.T, dtype=dtype)
        )
        points = x.reshape(-1, self.dim)
        values = np.empty((len(points), len(coefficients_t)), dtype=dtype)
        eval_recipe_many(
            points, coefficients_t, value_array, *recipe, self._root_value_idx, values
        )
        return drop_single_axes(values, x)

    def _ensure_compiled(self) -> None:
        """load the C functions, compile them if they are missing, e.g. after loading a polynomial on another machine

        Raises:
            ValueError: if compiling or loading the functions is not possible
        """
        if hasattr(self, "_c_eval_fct"):
            return
        if not self.c_file_compiled.exists():
            self._compile_c_file()
        try:
            self._load_c_functions()
        except OSError as exc:
            # e.g. the file system does not allow executing files (`noexec`),
            # or the library has been compiled for another C standard library
            raise ValueError(f"loading the compiled C file failed: {exc}") from exc

    def _load_c_functions(self) -> None:
        cdll = ctypes.CDLL(str(self.c_file_compiled))
        fct = getattr(cdll, c_evaluation.EVAL_FCT)
        fct.argtypes = (self._ctype_x, self._ctype_coeff)
        fct.restype = c_evaluation.C_TYPE_DOUBLE

        fct_many = getattr(cdll, c_evaluation.EVAL_MANY_FCT)
        # pointers to: x, coefficients (one row per polynomial), buffer, output
        fct_many.argtypes = (ctypes.c_void_p,) * 4 + (ctypes.c_size_t,) * 2
        fct_many.restype = None

        self._c_eval_fct = fct
        self._c_eval_many_fct = fct_many

    @property
    def _eval_fct(self) -> Callable:
        # NOTE: faster than checking for the attribute first
        try:
            return self._c_eval_fct
        except AttributeError:
            self._load_c_functions()
        return self._c_eval_fct

    @property
    def _eval_many_fct(self) -> Callable:
        if not hasattr(self, "_c_eval_many_fct"):
            self._load_c_functions()
        return self._c_eval_many_fct

    def _eval_c(self, x: np.ndarray) -> Union[float, np.ndarray]:
        coefficients = self._get_coefficient_matrix()
        if x.ndim == 2 or coefficients.shape[1] > 1:
            values = self._eval_c_many(x.reshape(-1, self.dim), coefficients)
            return drop_single_axes(values, x)

        self._ensure_compiled()
        # NOTE: copying the buffers is much faster than converting every element.
        # The coefficients must be copied, because the C function overwrites them.
        x_typed = self._ctype_x.from_buffer_copy(
            np.ascontiguousarray(x, dtype=FLOAT_DTYPE)
        )
        coeffs_typed = self._ctype_coeff.from_buffer_copy(
            np.ascontiguousarray(coefficients, dtype=FLOAT_DTYPE)
        )

        p_x = self._eval_fct(x_typed, coeffs_typed)
        return p_x

    def _eval_c_many(self, x: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
        """computes the values of all polynomials at all query points (rows of x) with a single C call"""
        self._ensure_compiled()
        # the C function requires plain, gapless arrays (e.g. no transposed or sliced views)
        requirements: Tuple[Literal["C_CONTIGUOUS"], Literal["ALIGNED"]] = (
            "C_CONTIGUOUS",
            "ALIGNED",
        )
        x = np.require(x, dtype=FLOAT_DTYPE, requirements=requirements)
        coefficients_t = np.require(
            coefficients.T, dtype=FLOAT_DTYPE, requirements=requirements
        )
        num_points, num_polynomials = len(x), len(coefficients_t)
        buffer = np.empty(self.num_monomials, dtype=FLOAT_DTYPE)
        values = np.empty((num_points, num_polynomials), dtype=FLOAT_DTYPE)
        self._eval_many_fct(
            x.ctypes.data,
            coefficients_t.ctypes.data,
            buffer.ctypes.data,
            values.ctypes.data,
            num_points,
            num_polynomials,
        )
        return values

    def _init_factorisation_state(self) -> None:
        pass

    def _get_cache_file_tag(self) -> str:
        return self._cache_file_tag

    def _get_c_file_name(self, ending: str = ".c") -> str:
        # NOTE: increase the version whenever the generated C functions change,
        # in order to not reuse incompatible cached files
        return f"eval_poly_v4{self._get_cache_file_tag()}_{hash(self)}{ending}"

    @property
    def c_file(self) -> Path:
        return get_cache_dir() / self._get_c_file_name()

    @property
    def c_file_compiled(self) -> Path:
        ending = f"_{c_evaluation.compiled_cache_tag()}{COMPILED_C_ENDING}"
        return get_cache_dir() / self._get_c_file_name(ending=ending)

    @property
    def recipe_file(self) -> Path:
        # NOTE: change the name whenever the format of the recipes changes. The cache is shared by all
        # environments of a user, which could contain different versions of this package
        return (
            get_cache_dir()
            / f"numpy_recipe{self._get_cache_file_tag()}_{hash(self)}.pickle"
        )

    def _write_c_file(self, path_out: Path, *, source_required: bool = True) -> None:
        num_ops = c_evaluation.read_c_num_ops(path_out)
        if num_ops is not None:
            self.num_ops = num_ops
            return
        # for compiling the instructions the factorisation must be computed first
        self._compute_factorisation()
        self._print("compiling C instructions ...")
        try:
            factorisation = self.factorisation
        except AttributeError:
            raise ValueError(
                "need a stored factorisation tree, but the reference to it has already been deleted. "
                "initialise class with 'keep_tree=True`"
            )
        self.num_ops = write_c_file(
            self.num_monomials,
            self.dim,
            path_out,
            factorisation,
            self.verbose,
            source_required=source_required,
        )

    def get_c_instructions(self) -> str:
        path = self.c_file
        self._print(f"reading C instructions from file {path}")
        with open(path) as c_file:
            instr = c_file.read()
        return instr

    def _compile_c_file(self) -> None:
        path_out = self.c_file_compiled
        # NOTE: do not look up the cache directory again
        path_in = path_out.with_name(self._get_c_file_name())
        if path_out.exists():
            # the compiled file does not contain the amount of operations
            self._write_c_file(path_in, source_required=False)
            self._print(f"using existing compiled C file {path_out}")
            return

        # NOTE: skip compiling C instructions if no compiler is available
        compiler = get_compiler()
        self._write_c_file(path_in)
        self._print(f"compiling to file {path_out}")
        compile_c_file(compiler, path_in, path_out)


class HornerMultivarPolynomialOpt(HornerMultivarPolynomial):
    """a Horner factorised polynomial with an optimal factorisation found by searching all possible factorisations

    Optimality in this context refers to the minimal amount of multiplications needed for evaluation
    in comparison to other Horner factorisations (not other factorisation/optimisation techniques).
    It is used like ``HornerMultivarPolynomial``.

    Example:
        The default approach factors out :math:`x_1` first, which occurs in the most monomials,
        but this is not optimal for every polynomial:

        >>> from multivar_horner import (
        ...     HornerMultivarPolynomial,
        ...     HornerMultivarPolynomialOpt,
        ... )
        >>> coefficients = [1.0, 2.0, 3.0]
        >>> exponents = [[0, 2, 1], [1, 1, 1], [1, 0, 0]]
        >>> print(HornerMultivarPolynomial(coefficients, exponents).num_ops)
        6
        >>> polynomial = HornerMultivarPolynomialOpt(coefficients, exponents)
        >>> print(polynomial.num_ops)
        5
        >>> print(polynomial([1.0, 2.0, 3.0]))
        27.0

    NOTES:

    * this requires MUCH more computational resources than just trying one factorisation
        (the number of possible factorisations is growing exponentially with the size of the polynomial!).

    * the search does not consider that factors which occur more than once are only being computed once.
        ``num_ops`` can hence be higher than with the default approach in some cases.
    """

    # NOTE: without this, unknown attributes could be set, e.g. when loading exports of incompatible versions
    __slots__: list[str] = []

    find_factorisation: Callable[[np.ndarray], Node] = staticmethod(
        find_optimal_factorisation
    )
    # NOTE: increase the version whenever the search may find different factorisations.
    # Otherwise `num_ops` of cached instructions does not match the factorisation tree
    _cache_file_tag = "_opt_v2"


class HornerMultivarPolynomialStable(HornerMultivarPolynomial):
    """a Horner factorised polynomial taking coefficient magnitudes into account

    Uses a running-error-guided heuristic based on Peña & Sauer (2000) to choose a
    factorisation tree that lowers the running error bound (and orders leaf sums from
    smallest to largest expected magnitude). This can reduce floating-point rounding
    error compared to ``HornerMultivarPolynomial`` when coefficients or input scales
    span wide ranges, at the cost of a slightly higher operation count in some cases.

    Example:
        >>> from multivar_horner import HornerMultivarPolynomialStable
        >>> coefficients = [1.0, 1e6, 1e-6, 2.0]
        >>> exponents = [[0, 0, 0], [3, 1, 0], [2, 0, 1], [1, 1, 1]]
        >>> polynomial = HornerMultivarPolynomialStable(coefficients, exponents)
        >>> print(polynomial([1.0, 1.0, 1.0]))
        1000003.000001

    Args:
        input_scale: float, sequence of floats, ndarray, or None, default=None
            positive finite half-widths ``R_d`` defining the expected evaluation box
            ``[-R_d, R_d]`` for each variable. A scalar is broadcast across all
            dimensions; ``None`` uses ``1.0`` in every dimension.

    Attributes:
        input_scale: 1D ``float64`` array of length ``dim`` storing the resolved scales

    NOTES:

    * The factorisation depends on the relative magnitudes of the coefficients passed at
      construction time (and on ``input_scale``). Cached instructions are keyed by a
      hash of the normalized monomial weights so different magnitude profiles never
      collide in cache.
    * Calling ``change_coefficients()`` still works and reuses the existing factorisation
      and compiled instructions for speed, but the chosen factorisation is only tuned for
      the original coefficient magnitudes. Construct a new instance if the magnitudes
      change substantially.
    * ``find_factorisation`` is an instance method on this class (using the monomial
      weights computed at construction time); use
      ``multivar_horner.classes.stable_factorisation.find_stable_factorisation()``
      for a standalone call.
    * Custom subclasses that override ``find_factorisation`` do not include
      ``_weights_cache_tag`` in their cache filenames (matching
      ``HornerMultivarPolynomial.__init_subclass__``).
    """

    __slots__ = [
        "_raw_input_scale",
        "input_scale",
        "_factorisation_weights",
        "_weights_cache_tag",
    ]

    _raw_input_scale: Optional[Union[float, Sequence[float], np.ndarray]]
    input_scale: np.ndarray
    _factorisation_weights: np.ndarray
    _weights_cache_tag: str

    # NOTE: increase the version whenever the search may find different factorisations.
    # Otherwise `num_ops` of cached instructions does not match the factorisation tree
    _cache_file_tag = "_stable_v1"
    _has_custom_factorisation: bool = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "find_factorisation" in cls.__dict__:
            cls._has_custom_factorisation = True

    def __init__(
        self,
        coefficients: Coefficients,
        exponents: Exponents,
        *,
        rectify_input: bool = True,
        compute_representation: bool = False,
        verbose: bool = False,
        keep_tree: bool = False,
        store_c_instr: bool = False,
        store_numpy_recipe: bool = False,
        coeff_fmt_str: str = DEFAULT_COEFF_FMT_STR,
        factor_fmt_str: str = DEFAULT_FACTOR_FMT_STR,
        input_scale: Optional[Union[float, Sequence[float], np.ndarray]] = None,
    ) -> None:
        self._raw_input_scale = input_scale
        super().__init__(
            coefficients,
            exponents,
            rectify_input=rectify_input,
            compute_representation=compute_representation,
            verbose=verbose,
            keep_tree=keep_tree,
            store_c_instr=store_c_instr,
            store_numpy_recipe=store_numpy_recipe,
            coeff_fmt_str=coeff_fmt_str,
            factor_fmt_str=factor_fmt_str,
        )

    def _init_factorisation_state(self) -> None:
        self.input_scale = validate_input_scale(self._raw_input_scale, self.dim)
        self._raw_input_scale = None
        self._factorisation_weights = compute_monomial_weights(
            self.exponents, self.coefficients, input_scale=self.input_scale
        )
        # Hash exact canonical float64 weights so distinct weight vectors (including
        # near-ties that flip leaf or factor ordering) can never collide in cache.
        weight_bytes = np.ascontiguousarray(
            self._factorisation_weights + 0.0, dtype=FLOAT_DTYPE
        ).tobytes()
        self._weights_cache_tag = hashlib.sha256(weight_bytes).hexdigest()[:16]

    def _get_cache_file_tag(self) -> str:
        if self._has_custom_factorisation:
            return self._cache_file_tag
        return f"{self._cache_file_tag}_{self._weights_cache_tag}"

    def find_factorisation(self, exponents: np.ndarray) -> Node:  # type: ignore[override]
        if len(exponents) != len(self._factorisation_weights):
            raise ValueError(
                f"expected {len(self._factorisation_weights)} monomials matching the "
                f"stored weights, got {len(exponents)}"
            )
        return _find_stable_factorisation_from_weights(
            exponents, self._factorisation_weights
        )

    def get_partial_derivative(self, i: int, **kwargs: Any) -> Self:
        kwargs.setdefault("input_scale", self.input_scale)
        return super().get_partial_derivative(i, **kwargs)
