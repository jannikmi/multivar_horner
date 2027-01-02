Changelog
=========

Unreleased
__________

documentation:

* The package is available on conda-forge, where it always includes Numba. See the installation instructions.

4.1.1 (2027-01-01)
__________________

bugfixes:

* Compiling the same polynomial concurrently on Windows no longer fails when another
  process has already loaded the compiled library.
  Contributed by `dubstefu <https://github.com/dubstefu>`__ in `#261 <https://github.com/jannikmi/multivar_horner/pull/261>`__.

performance:

* C evaluation is faster for polynomials with squares, which are now computed by multiplication instead of calling ``pow()``.
  Previously cached C instructions are not reused.
  Contributed by `dubstefu <https://github.com/dubstefu>`__ in `#249 <https://github.com/jannikmi/multivar_horner/pull/249>`__.
* Constructing polynomials with many coefficients is faster, also with cached instructions: duplicate exponent vectors are found more quickly.
  Contributed by `dubstefu <https://github.com/dubstefu>`__ in `#255 <https://github.com/jannikmi/multivar_horner/pull/255>`__.

documentation:

* Compare the speed of the canonical form with both the C and Numba backends of ``HornerMultivarPolynomial``.
  Contributed by `dubstefu <https://github.com/dubstefu>`__ in `#257 <https://github.com/jannikmi/multivar_horner/pull/257>`__.
* The documentation uses the Furo theme, which has a dark mode and works better on phones.
* The comparison with SymPy and NumPy and the conversion of polynomials from other libraries have their own pages.

internal:

* The cache tests no longer try to delete loaded libraries on Windows.
  Contributed by `dubstefu <https://github.com/dubstefu>`__ in `#258 <https://github.com/jannikmi/multivar_horner/pull/258>`__.
* Use uv for development and building the package, and tox-uv for isolated test environments.
  Contributed by `dubstefu <https://github.com/dubstefu>`__ in `#236 <https://github.com/jannikmi/multivar_horner/pull/236>`__.

4.1.0 (2026-12-31)
__________________

API:

* ``HornerMultivarPolynomial`` now tries three deterministic greedy factorisation strategies and keeps
  the one with the fewest multiplications, see the documentation. Previously cached instructions are not reused.
  Contributed by `dubstefu <https://github.com/dubstefu>`__ in `#227 <https://github.com/jannikmi/multivar_horner/pull/227>`__.
* ``HornerMultivarPolynomialOpt`` now uses the default Horner factorisation when repeated-factor reuse makes it strictly cheaper; ties keep the searched factorisation.
  Contributed by `SatyaA27 <https://github.com/SatyaA27>`__ in `#220 <https://github.com/jannikmi/multivar_horner/pull/220>`__.

bugfixes:

* Polynomials exported by an earlier version with their factorisation (e.g. ``keep_tree=True``) keep it,
  but new polynomials no longer reuse its possibly outdated instructions from the cache.
  Version 4.0.1 and earlier can not load Horner polynomials exported by this version.
  Contributed by `zwei0213 <https://github.com/zwei0213>`__ in `#226 <https://github.com/jannikmi/multivar_horner/pull/226>`__.

internal:

* Test the evaluation results against SymPy and NumPy, with the same methods as in the speed comparison.
* Compare the numerical error with the Horner schemes of SymPy and NumPy, see the documentation.
* Compare the evaluation time of dense and sparse polynomials with SymPy and NumPy, see the documentation.
* Compare the time to the first result including the setup, and update the recommendations which method to use.

4.0.1 (2026-12-29)
__________________

* The README is written in Markdown, since PyPI shows reStructuredText descriptions as plain text.
* Python 3.15 is tested and listed in the package classifiers.

internal:

* Run the tests, including the ones on macOS, every week.

4.0.0 (2026-12-29)
__________________

breaking:

* Rename the module ``global_settings`` to ``constants``. The type aliases are in the new module ``typing_aliases``
  with new names, e.g. ``TYPE_COEFFICIENTS`` is now ``Coefficients``. ``DEBUG`` and ``BOOL_DTYPE`` have been removed.
* Polynomials are only equal (``==``) if their coefficients are equal as well.
* Unknown arguments raise a ``TypeError`` instead of being ignored.
* All options of the polynomial classes and their methods must be given as keyword arguments,
  e.g. ``compute_representation=True``.
* Polynomials copy the given coefficients and exponents. Modifying these arrays later on does
  not change the polynomial any more, use ``change_coefficients()`` instead.
* ``str()`` of Horner polynomials returns e.g. ``[#ops=7] p(x)`` instead of an empty string
  without ``compute_representation=True``, like ``MultivarPolynomial``.
* Coefficients assigned to the attribute ``coefficients`` must have the shape ``(N, 1)`` or ``(N, k)``.
* Attributes of Horner polynomials which are only required for the evaluation are private, e.g.
  ``recipe``, ``use_c_eval``, ``value_array_length`` and ``c_eval_fct``. The methods ``print()`` and
  ``get_c_file_name()`` are private as well.
* ``change_coefficients()`` raises a ``ValueError`` instead of an ``AssertionError`` if the
  amount of coefficients does not match the exponents.
* Store the cached evaluation instructions in the cache directory of the user instead of
  ``site-packages/__pycache__``. The environment variable ``MULTIVAR_HORNER_CACHE_DIR``
  replaces ``global_settings.PATH2CACHE``.
* ``get_partial_derivative()`` raises a ``ValueError`` instead of an ``AssertionError`` for
  invalid dimensions.
* The conversion of the input raises an error for exponents which are not integers or too large,
  and for complex numbers, strings and ``None``, instead of silently changing their values.
* ``str(factorisation_tree)`` returns the structure of the tree instead of a formula. Use
  ``compute_string_representation()`` of the polynomial for obtaining the formula.
* Replace the class attribute ``root_class`` of the Horner polynomials with
  ``find_factorisation``, a function which returns the factorisation tree for given exponents.
* Horner polynomials which have been exported by an earlier version can not be loaded: `how to convert them
  <https://multivar-horner.readthedocs.io/en/latest/1_usage.html#converting-exported-polynomials-of-earlier-versions>`__.

API:

* Lists and arrays of any real data type are accepted without ``rectify_input=True``, also by
  ``eval_complex()``. Pass ``rectify_input=False`` to `only accept the exact data types
  <https://multivar-horner.readthedocs.io/en/latest/1_usage.html#data-types>`__.
* Ship a ``py.typed`` marker so type checkers use the package's type annotations, and add
  usage examples to the docstrings of the public classes.
  Contributed by `delinquentq <https://github.com/delinquentq>`__ in `#185 <https://github.com/jannikmi/multivar_horner/pull/185>`__.
* ``total_degree``, ``maximal_degree`` and ``MultivarPolynomial.num_ops`` are Python integers
  instead of NumPy integers.
* Support NumPy 2.6 (now requires NumPy >=2.2,<2.7). Numba can still require an older version.
* Support `multiple polynomials which share the same exponents
  <https://multivar-horner.readthedocs.io/en/latest/1_usage.html#evaluating-multiple-polynomials-with-the-same-exponents>`__,
  and add the attribute ``num_polynomials``.
  Contributed by `dubstefu <https://github.com/dubstefu>`__ in `#155 <https://github.com/jannikmi/multivar_horner/pull/155>`__.
* Constructing Horner polynomials with the default heuristic is faster.
* The search for optimal factorisations (``HornerMultivarPolynomialOpt``) is much faster and
  requires less memory. It can find a different factorisation, so ``num_ops`` can differ.
* ``factorisation_tree`` and ``factor_container`` consist of immutable data classes.

documentation:

* Describe how to create polynomials `from SymPy, NumPy and scikit-learn
  <https://multivar-horner.readthedocs.io/en/latest/1_usage.html#polynomials-from-other-libraries>`__.

bugfix:

* Importing the package does not create a directory any more, which failed for read-only
  installations. With Numba installed, the import also works if its cache is not writable.
* Use ``numpy+numba`` evaluation if the compiled C instructions can not be loaded, e.g. from a
  file system mounted with ``noexec``.
* Concurrent processes never read incomplete ``numpy+numba`` recipes from the cache.
* Support coefficients with non-native byte order for ``MultivarPolynomial``.
* Fix the string representation of Horner polynomials for exponents from 10 to 19 and similar
  ones: ``x_1^12`` was shown as ``x_12``.
* ``change_coefficients()`` also works for deeply nested factorisations with ``keep_tree=True``.
* ``keep_tree=True`` and ``compute_representation=True`` also work for Horner polynomials
  if cached evaluation instructions are being reused.
* Fix ``MultivarPolynomial.num_ops`` with Numba if the sum of all exponents exceeds the range of ``uint32``.

internal:

* Reduce the memory required for finding the Horner factorisation of large polynomials.
* Compute the factors of Horner polynomials only once per query point for all polynomials
  sharing the same exponents.
* Evaluate single and multiple polynomials with the same compiled functions.
* The generated C functions changed. Cached instructions of earlier versions are not reused.
* Run the macOS tests in a separate, manual workflow.
* Test the numerical stability on all platforms, by comparing with exact rational arithmetic
  instead of 128-bit floats.
* Update the figures of the numerical benchmarks in the documentation. They are reproducible now.
* Test properties which every factorisation must fulfil, independent of the heuristic in use.
* Represent factorisations with immutable data classes and process them with functions.
* Replace the A* search for optimal factorisations with a branch-and-bound method.


3.3.0 (2026-12-28)
__________________

* ``eval()`` and ``eval_complex()`` accept multiple query points at once, given as an array
  with shape ``(num_points, dim)``. For Horner polynomials this is much
  faster than evaluating the points one by one, if a C compiler or Numba is being used.
  With Numba installed, the first import of the package takes longer.
* Support read-only, unaligned and non-native byte order query points with Numba.
* Restore ``num_ops`` when cached C evaluators are reused, instead of reporting 0.
  Contributed by `dorioku <https://github.com/dorioku>`__ in `#134 <https://github.com/jannikmi/multivar_horner/pull/134>`__.
* ``num_ops`` now is the amount of multiplications for every evaluation method. With C
  evaluation it also included additions and counted exponentiations differently. With
  ``numpy+numba`` it was too low for products of more than two factors.
* Fix ``HornerMultivarPolynomialOpt``, which used the default heuristic instead of
  searching for an optimal factorisation. Constructing it now takes longer.
* Fix the optimal factorisation search, which could return a factorisation with more
  multiplications than necessary.
* Fix ``export_pickle()`` for Horner polynomials, and ``change_coefficients()`` after
  the polynomial has been evaluated.
* Compile missing C instructions again when evaluating a polynomial, or use the
  ``numpy+numba`` evaluation if there is no compiler, instead of raising an error.
* Fix ``unused_variables``, ``total_degree`` and ``euclidean_degree``, which were
  computed along the wrong axis of the exponents.
* ``get_partial_derivative()`` and ``get_gradient()`` return the zero polynomial for
  variables the polynomial does not depend on, instead of raising an error.
* Speed up ``eval()`` with C evaluation, especially for polynomials with many
  monomials. Compiling large polynomials for the first time takes longer.
* Support NumPy 2.5 (now requires NumPy >=2.2,<2.6).
* Add ``CITATION.cff`` with the citation metadata of this package.


3.2.1 (2026-09-17)
__________________

* Separate compiled C evaluation caches by operating system and process
  architecture, avoiding incompatible Intel/ARM library reuse.
* Target the running Python architecture when compiling on macOS and publish
  cached libraries only after successful compilation.
* Test both evaluation backends on macOS ARM64 in CI.
* Refresh locked development and documentation dependencies, including pytest,
  Requests, Pygments, cryptography, idna, and urllib3.
* Verify the published wheel and source distribution byte-for-byte and test a
  clean installation from PyPI before creating the GitHub release.
* Fix the complex-evaluation documentation example for NumPy 2.x and the
  current ``eval_complex()`` API.


3.2.0 (2026-09-13)
__________________

* Require Python >=3.12,<4 following the SPEC 0 Python support window, without restricting future Python 3 minor releases; test Python 3.12–3.14.
* Require NumPy >=2.2,<2.5 following the SPEC 0 support window; remove NumPy 1.x testing.
* Require Numba >=0.64 for the optional accelerator. Python 3.8–3.11 users should retain 3.1.x.
* Collect the real/complex Hypothesis tests and propagate failures from shared evaluation assertions.
* Validate built distributions in clean environments before publishing.



internal:

- updated GitHub Actions workflow: skip publishing existing versions
- included ruff pre commit hook
- updated dependency lock
- included tests for python 3.12


3.1.0 (2023-02-15)
__________________

* supporting evaluation at complex query points as requested in issue #37

internal:
* hypothesis tests: evaluation equality of Horner and regular polynomials (up to numerical errors)
* added mypy typing pre-commit hook


3.0.5 (2022-12-10)
__________________

* bump pytest dependency version to ``>=7,<8`` (vulnerability fix)
* less strict dependency pinning to support python 3.11
* added python 3.11 tests (not yet supporting numba)
* disabled numerical stability tests due to missing numpy support for high precision 128-bit float on arm64 architecture

3.0.4 (2022-07-10)
__________________

* bump numpy dependency version to ``1.22`` (vulnerability fix)
* officially supported python versions ``>=3.8,<3.11`` (due to numpy and numba constraints)


3.0.3 (2022-06-15)
__________________

* bugfix: packaging. now completely based on pyproject.toml (poetry)


3.0.2 (2022-06-14)
__________________

* bugfix: optional ``numba`` dependency. numba imports were not optional
* bugfix: create __cache__ dir if not exists
* minor documentation improvements
* bumping dependencies


3.0.1 (2021-12-04)
__________________

ATTENTION: major changes:

* introduced the default behavior of compiling the evaluation instructions in C code (C compiler required)
* the previous ``numpy+numba`` evaluation using "recipes" is the fallback option in case the C file could not be compiled
* as a consequence dropping ``numba`` as a required dependency
* added the "extra" ``numba`` to install on demand with: ``pip install multivar_horner[numba]``
* introduced custom polynomial hashing and comparison operations
* using hash to cache and reuse the instructions for evaluation (for both C and recipe instructions)
* introduced constructions argument ``store_c_instr`` (``HornerMultivarPolynomial``) to force the storage of evaluation code in C for later usage
* introduced constructions argument ``store_numpy_recipe`` (``HornerMultivarPolynomial``) to force the storage of the custom "recipe" data structure required for the evaluation using ``numpy`` and ``numba``
* introduced class ``HornerMultivarPolynomialOpt`` for optimal Horner Factorisations to separate code and simplify tests
* as a consequence dropped construction argument ``find_optimal`` of class ``HornerMultivarPolynomial``
* introduced constructions argument ``verbose`` to show the output of status print statements
* dropping official python3.6 support because ``numba`` did so (supporting Python3.7+)

internal:

* using poetry for dependency management
* using GitHub Actions for CI instead of travis


2.2.0 (2021-02-04)
__________________

ATTENTION: API changes:

* removed ``validate_input`` arguments. input will now always be validated (otherwise the numba jit compiled functions will fail with cryptic error messages)
* black code style
* pre-commit checks


2.1.1 (2020-10-01)
__________________

Post-JOSS paper review release:

* Changed the method of counting the amount of operations of the polynomial representations. Only the multiplications are being counted. Exponentiations count as (exponent-1) operations.
* the numerical tests compute the relative average error with an increased precision now
* Improve the wording of the paper.
  Contributed by `dpsanders <https://github.com/dpsanders>`__ in `#19 <https://github.com/jannikmi/multivar_horner/pull/19>`__ and `#20 <https://github.com/jannikmi/multivar_horner/pull/20>`__.


2.1.0 (2020-06-15)
__________________


ATTENTION: API changes:

* ``TypeError`` and ``ValueError`` are being raised instead of ``AssertionError`` in case of invalid input parameters with ``validate_input=True``
* added same parameters and behavior of ``rectify_input`` and ``validate_input`` in the ``.eval()`` function of polynomials


internal:

* Use ``np.asarray()`` instead of ``np.array()`` to avoid unnecessary copies
  Contributed by `elcorto <https://github.com/elcorto>`__ in `#15 <https://github.com/jannikmi/multivar_horner/pull/15>`__ and `#16 <https://github.com/jannikmi/multivar_horner/pull/16>`__.
* more test cases for invalid input parameters



2.0.0 (2020-04-28)
__________________

* BUGFIX: factor evaluation optimisation caused errors in rare cases. this optimisation has been removed completely. every factor occurring in a factorisation is being evaluated independently now. this simplifies the factorisation process. the concept of "Goedel ID" (=unique encoding using prime numbers) is not required any more
* ATTENTION: changed polynomial degree class attribute names to comply with naming conventions of the scientific literature
* added __call__ method for evaluating a polynomial in a simplified notation ``v=p(x)``
* fixed dependencies to: ``numpy>=1.16``, ``numba>=0.48``
* clarified docstrings (using Google style)
* more verbose error messages during input verification
* split up ``requirements.txt`` (into basic dependencies and test dependencies)
* added sphinx documentation
* updated benchmark results

tests:

* added test for numerical stability
* added plotting features for evaluating the numerical stability
* added tests comparing functionality to 1D ``numpy`` polynomials
* added tests comparing functionality to naive polynomial evaluation
* added basic API functionality test

internal:

* added class ``AbstractPolynomial``
* added typing
* adjusted publishing routine
* testing multiple python versions
* using the specific tags of the supported python version for the build wheels
* removed ``example.py``


1.3.0 (2020-03-14)
__________________


* NEW FEATURE: changing coefficients on the fly with ``poly.change_coefficients(coeffs)``
* NEW DEPENDENCY: ``python3.6+`` (for using f'' format strings)
* the real valued coefficients are now included in the string representation of a factorised polynomial
* add contribution guidelines
* added instructions in readme, ``example.py``
* restructured the factorisation routine (simplified, clean up)
* extended tests


1.2.0 (2019-05-19)
__________________

* support of newer numpy versions (ndarray.max() not supported)
* added plotting routine (partly taken from tests)
* added plots in readme
* included latest insights into readme


1.1.0 (2019-02-27)
__________________

* added option `find_optimal` to find an optimal factorisation with A* search, explanation in readme
* optimized heuristic factorisation (more clean approach using just binary trees)
* dropped option `univariate_factors`
* added option `compute_representation` to compute the string representation of a factorisation only when required
* added option `keep_tree` to keep the factorisation tree when required
* clarification and expansion of readme and `example.py`
* explained usage of optional parameters `rectify_input=True` and `validate_input=True`
* explained usage of functions `get_gradient()` and `get_partial_derivative(i)`
* averaged runtime in speed tests


1.0.1 (2018-11-12)
__________________

* introducing option to only factor out single variables with the highest usage with the optional parameter ``univariate_factors=True``
* compute the number of operations needed by the horner factorisation by the length of its recipe (instead of traversing the full tree)
* instead of computing the value of scalar factors with exponent 1, just copy the values from the given x vector ("copy recipe")
* compile the initial value array at construction time


1.0.0 (2018-11-08)
__________________

* first stable release


0.0.1 (2018-10-05)
__________________

* birth of this package
