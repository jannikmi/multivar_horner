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
* In a sample of 3000 polynomials the average ``num_ops`` was 18.0 in canonical form, 9.6 with the default heuristic and 9.5 with the optimal factorisation.
  The optimal factorisation used fewer multiplications than the heuristic in 352 cases (11.7%) and more in 116 (3.9%).
  For each size from 2 to 6 monomials, 600 polynomials were drawn with ``rng = np.random.default_rng(207)``.
  Each draw used ``np.array(np.unravel_index(rng.choice(64, size, replace=False), (4, 4, 4))).T`` as the exponent matrix.
* in some cases this approach currently is trying all possible factorisations, because the lower bound in use is too optimistic (= brute force, further analysis and improvements needed)
* this requires MUCH more computational resources than just trying one factorisation (the number of possible factorisations is growing exponentially with the size of the polynomial!).
* there are possibly many optimal Horner factorisations of a multivariate polynomial. one could easily adapt this approach to find all optimal Horner factorisations
* even an optimal Horner factorisation must not be the globally minimal representation of a polynomial. there are possibly better types of factorisations and techniques: e.g. "algebraic factorisation", "common subexpression elimination"
* there are multiple possible concepts of optimality (or minimality) of a polynomial
