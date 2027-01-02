<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jannikmi/multivar_horner/master/docs/_static/banner_dark.svg">
    <img src="https://raw.githubusercontent.com/jannikmi/multivar_horner/master/docs/_static/banner_light.svg" alt="multivar_horner: fast and numerically stable evaluation of multivariate polynomials in Python">
  </picture>
</p>

<div align="center">

[![Build status](https://github.com/jannikmi/multivar_horner/actions/workflows/build.yml/badge.svg?branch=master)](https://github.com/jannikmi/multivar_horner/actions?query=branch%3Amaster)
[![documentation status](https://readthedocs.org/projects/multivar_horner/badge/?version=latest)](https://multivar-horner.readthedocs.io/en/latest/?badge=latest)
[![supported Python versions](https://img.shields.io/pypi/pyversions/multivar_horner.svg)](https://pypi.python.org/pypi/multivar-horner)
[![wheel](https://img.shields.io/pypi/wheel/multivar-horner.svg)](https://pypi.python.org/pypi/multivar-horner)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://github.com/pre-commit/pre-commit)
[![Total PyPI downloads](https://pepy.tech/badge/multivar-horner)](https://pepy.tech/project/multivar-horner)
[![latest version on PyPI](https://img.shields.io/pypi/v/multivar_horner.svg)](https://pypi.python.org/pypi/multivar-horner)
[![latest version on conda-forge](https://img.shields.io/conda/vn/conda-forge/multivar_horner.svg)](https://anaconda.org/conda-forge/multivar_horner)
[![JOSS status](https://joss.theoj.org/papers/0b514c6894780f3cc81ed88c141631d4/status.svg)](https://joss.theoj.org/papers/0b514c6894780f3cc81ed88c141631d4)
[![DOI](https://zenodo.org/badge/155578190.svg)](https://zenodo.org/badge/latestdoi/155578190)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

</div>

`multivar_horner` takes the coefficients and exponents of a polynomial in any number of variables and
rewrites it with a multivariate [Horner scheme ("Horner's method", "Horner's rule")](https://en.wikipedia.org/wiki/Horner%27s_method).
The result requires fewer operations, which makes the evaluation faster and reduces rounding errors.
The evaluation is compiled to C, or just in time with Numba.

![Example: evaluating a polynomial with four monomials takes 10 multiplications in canonical form, and 7 after factoring out x_1 repeatedly with a Horner factorisation.](https://raw.githubusercontent.com/jannikmi/multivar_horner/master/docs/_static/horner_factorisation.svg)

## Quick start

``` console
pip install multivar_horner
```

``` python
from multivar_horner import HornerMultivarPolynomial

# p(x) = 5.0 + 1.0 x_1^3 x_2 + 2.0 x_1^2 x_3 + 3.0 x_1 x_2 x_3
# one row per monomial, one exponent column per variable
coefficients = [5.0, 1.0, 2.0, 3.0]
exponents = [[0, 0, 0], [3, 1, 0], [2, 0, 1], [1, 1, 1]]

# finds p(x) = x_1 (x_1 (x_1 (1.0 x_2) + 2.0 x_3) + 3.0 x_2 x_3) + 5.0
# 7 instead of 10 multiplications
p = HornerMultivarPolynomial(coefficients, exponents)

p([-2.0, 3.0, 1.0])  # -29.0

# evaluate many points at once: one row per point
p([[-2.0, 3.0, 1.0], [1.0, 1.0, 1.0]])  # array([-29.,  11.])
```

NumPy arrays are accepted as well, and faster for many points.

By default the evaluation is compiled with a C compiler (`gcc` or `cc`).
If none is installed, install Numba as well:

``` console
pip install "multivar_horner[numba]"
```

The package on conda-forge always includes Numba:

``` console
conda install -c conda-forge multivar_horner
```

Already have a polynomial in another library?
[Convert it from SymPy, NumPy or scikit-learn](https://multivar-horner.readthedocs.io/en/latest/conversions.html) in a few lines.

## Numerical error

<img src="https://raw.githubusercontent.com/jannikmi/multivar_horner/master/docs/_static/num_err_growth.png" width="560" alt="Median relative numerical error of random polynomials by number of coefficients, on logarithmic axes: the error of the canonical form grows from about 1e-16 to 1e-14, the error of the Horner factorisation stays below 3e-16.">

The larger the polynomial, the more accurate is the Horner factorisation compared to the canonical form (the plain sum of all monomials).
Other Horner schemes have a similar advantage, see the [benchmarks](https://multivar-horner.readthedocs.io/en/latest/comparison.html#numerical-error).

## Compared to SymPy and NumPy

When evaluating many points at once, `multivar_horner` is usually faster than SymPy and NumPy
for polynomials with more than about 20 coefficients.
It works for any number of variables, while `numpy.polynomial` only supports up to three,
and is more accurate than SymPy with its default precision.
See the [comparison](https://multivar-horner.readthedocs.io/en/latest/comparison.html) in the documentation for all results.

## When to use it

Finding the factorisation takes time once, every evaluation is faster afterwards.
This package is a good fit if

- the same polynomial is evaluated many times, e.g. for interpolation, surrogate models or simulations,
- the polynomial has many monomials, variables or high degrees, or
- the numerical error of the evaluation matters.

It also supports [partial derivatives and gradients](https://multivar-horner.readthedocs.io/en/latest/1_usage.html#computing-the-partial-derivative-of-a-polynomial),
[complex query points](https://multivar-horner.readthedocs.io/en/latest/1_usage.html#evaluating-a-polynomial-at-complex-query-points)
and [multiple polynomials with the same exponents](https://multivar-horner.readthedocs.io/en/latest/1_usage.html#evaluating-multiple-polynomials-with-the-same-exponents).

It is not a good fit for

- only a few evaluations: the setup is not worth it. Use NumPy, or `MultivarPolynomial` with Numba installed,
  which evaluates polynomials without factorising them,
- evaluating small polynomials one point at a time: `sympy.horner()` with `lambdify()` is faster,
- polynomials in a single variable: `numpy.polynomial` is usually sufficient, or
- symbolic computations, e.g. expanding or solving polynomials: use a computer algebra system like SymPy.

The documentation contains [recommendations for each use case](https://multivar-horner.readthedocs.io/en/latest/comparison.html#which-method-to-use).

## Requirements

Python >=3.12 and NumPy >=2.2. Fast evaluation also needs a C compiler (`gcc` or `cc`) or Numba.
For Python 3.8–3.11 use version 3.1.
See the [supported environments](https://multivar-horner.readthedocs.io/en/latest/0_getting_started.html#supported-environments) for details.

Also see:

- [Documentation](https://multivar-horner.readthedocs.io/en/latest/)
- [GitHub](https://github.com/jannikmi/multivar_horner)
- [PyPI](https://pypi.python.org/pypi/multivar_horner/)
- [conda-forge](https://anaconda.org/conda-forge/multivar_horner)
- [paper (JOSS)](https://joss.theoj.org/papers/10.21105/joss.02392)
- [paper (arXiv)](https://arxiv.org/abs/2007.13152)

## Citing

If you use `multivar_horner` in your research, please cite the accompanying paper in the Journal of Open Source Software:

> Michelfeit, J., (2020). multivar_horner: A Python package for computing Horner factorisations of multivariate polynomials.
> Journal of Open Source Software, 5(54), 2392, <https://doi.org/10.21105/joss.02392>

``` bibtex
@article{Michelfeit2020,
    doi = {10.21105/joss.02392},
    url = {https://doi.org/10.21105/joss.02392},
    year = {2020},
    publisher = {The Open Journal},
    volume = {5},
    number = {54},
    pages = {2392},
    author = {Jannik Michelfeit},
    title = {multivar_horner: A Python package for computing Horner factorisations of multivariate polynomials},
    journal = {Journal of Open Source Software}
}
```

The citation metadata is also available in the machine readable
[CITATION.cff](https://github.com/jannikmi/multivar_horner/blob/master/CITATION.cff) file
(on GitHub: "Cite this repository" in the sidebar).
Please mention the version of `multivar_horner` you used.
