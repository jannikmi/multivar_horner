.. _optimal:

=============================
Optimal Horner Factorisations
=============================

See :ref:`this code <optimal_usage>` for an example usage.


Instead of using a heuristic to choose the next factor one can allow a search over all possible (meaningful) factorisations in order to arrive at a minimal Horner factorisation.
The amount of possible factorisations however is increasing exponentially with the degree of a polynomial and its amount of monomials.
The search in use is a branch-and-bound method, similar to the one suggested in :cite:`kojima2008efficient` (ch. 3.1). Starting with the entire polynomial:

* Determine all meaningful factors (= contained in at least two monomials). Factoring out a factor splits the polynomial into two smaller polynomials
* Rank all factors according to a lower bound of the amount of operations required after factoring them out
* Find the optimal factorisation of the smaller polynomials in the same way, beginning with the most promising factor
* Stop when the lower bounds of all remaining factors are not better than the best factorisation found so far

Factoring out the same factors in a different order leads to identical smaller polynomials. Their optimal factorisation is only being computed once.

This approach is guaranteed to yield a minimal Horner factorisation, but its performance highly depends on the lower bound in use: Irrelevant factorisations are only being ignored if the bound is not too optimistic in estimating the amount of operations. On the other hand the bound must be easy to compute, because it would otherwise be computationally cheaper to just try all different factorisations.


Even with a good lower bound this method is only traceable for small polynomials because of its increased resource requirements.
Since experiments show that factorisations obtained by choosing one factorisation according to a heuristic have the same or only a slightly higher amount of included operations :cite:`kojima2008efficient` (ch. 7), the computational effort of this approach is not justifiable in most cases.
A use case however is to compute and store a minimal representation of a polynomial in advance if possible.

**NOTES:**

* "minimal" refers to the amount of multiplications. The search does not consider that factors which occur more than once are only being computed once. In some cases the reported ``num_ops`` can hence be higher than with the default heuristic.
* the gain compared to the default heuristic is usually small: for 3000 random polynomials with 3 variables, 2 to 6 monomials and exponents up to 3, the average ``num_ops`` was 17.4 in canonical form, 9.5 with the heuristic and 9.3 with the optimal factorisation. The optimal factorisation had a lower ``num_ops`` than the heuristic one in 16% and a higher one in 3% of the cases.
* in some cases this approach currently is trying all possible factorisations, because the lower bound in use is too optimistic (= brute force, further analysis and improvements needed)
* this requires MUCH more computational resources than just trying one factorisation (the number of possible factorisations is growing exponentially with the size of the polynomial!).
* there are possibly many optimal Horner factorisations of a multivariate polynomial. one could easily adapt this approach to find all optimal Horner factorisations
* even an optimal Horner factorisation must not be the globally minimal representation of a polynomial. there are possibly better types of factorisations and techniques: e.g. "algebraic factorisation", "common subexpression elimination"
* there are multiple possible concepts of optimality (or minimality) of a polynomial


.. _stochastic:

Stochastic Local Search
-----------------------

See :ref:`this code <stochastic_usage>` for an example usage.

For polynomials that are too large for the exact branch-and-bound search,
``HornerMultivarPolynomialStochastic`` uses a stochastic local search inspired by
:cite:`ruijl2014local` (building on :cite:`kuipers2013improving`).
Unlike ``HornerMultivarPolynomialOpt``, it evaluates the exact deduplicated
multiplication count (``num_ops``), where each unique scalar and monomial factor is
counted only once:

* Start from the best of the default most-common-factor heuristic, a savings-greedy
  factorisation, and a factor-reuse-aware greedy factorisation. This guarantees that
  ``num_ops`` never exceeds the default heuristic's ``num_ops``.
* Iteratively perturb a random subtree by choosing an alternative scalar factor (or
  leaving small subtrees of up to 3 monomials unfactorised when that allows better
  factor reuse elsewhere), accepting improving and sideways moves.
* Periodically restart from a randomized greedy factorisation after stagnation.
* Stop when ``max_iterations`` or ``max_time`` is reached.

**Benchmarks (seed=0):**

Reproduce with ``python -m scripts.stochastic_benchmark``:

* Small polynomials (250 random polynomials, 3 variables, exponents up to 3, 2 to 6 monomials):
  mean ``num_ops`` was 9.87 with the default heuristic (0.07 ms),
  9.60 with ``HornerMultivarPolynomialOpt`` (0.12 ms),
  and 9.42 with ``HornerMultivarPolynomialStochastic(max_iterations=100)`` (2.96 ms;
  -4.5% vs. greedy, lower in 29.2%, higher in 0.0%, matching or beating ``Opt`` in 98.8%
  and strictly beating ``Opt`` in 16.8% due to shared-factor deduplication).
* Medium and large polynomials (mean ``num_ops`` reduction vs. default heuristic):
  3 variables / exponents up to 3 / 20 to 40 monomials (n=30): -3.8% at 100 iterations (13.9 ms) and -5.1% at 300 iterations (37.1 ms);
  4 variables / exponents up to 4 / 40 to 100 monomials (n=20): -8.8% at 100 iterations (34.1 ms) and -9.8% at 300 iterations (94.3 ms);
  5 variables / exponents up to 4 / 100 to 200 monomials (n=10): -8.2% at 100 iterations (78.1 ms) and -8.7% at 300 iterations (237.6 ms).

(Measured on Python 3.12.7 / NumPy 2.5.5, Windows AMD64; timings are setup/search time only and exclude C compilation, which adds roughly 30 ms.)

**When to use:** for small polynomials where the greedy heuristic or ``HornerMultivarPolynomialOpt`` finishes in under a millisecond, stochastic search is roughly 42× slower than greedy and 25× slower than ``Opt`` in search time for a small absolute saving. It pays off for medium and large polynomials that are evaluated frequently enough to amortize tens to hundreds of milliseconds of search time.

Deterministic runs (fixed ``seed`` without a positive ``max_time``) store cached
instructions under a hash of their configuration; zero-budget runs share a single
deterministic entry independent of ``seed``. Runs with ``seed=None`` or
``max_time > 0.0`` use a private temporary directory cleaned up at process exit so
non-deterministic results never pollute or mismatch the shared cache.
