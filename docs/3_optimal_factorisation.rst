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
* the gain compared to the default heuristic is usually small: for 3000 random polynomials with 3 variables, up to 6 monomials and exponents up to 3, the average ``num_ops`` was 17.4 in canonical form, 9.5 with the heuristic and 9.3 with the optimal factorisation. The optimal factorisation had a lower ``num_ops`` than the heuristic one in 16% and a higher one in 3% of the cases.
* in some cases this approach currently is trying all possible factorisations, because the lower bound in use is too optimistic (= brute force, further analysis and improvements needed)
* this requires MUCH more computational resources than just trying one factorisation (the number of possible factorisations is growing exponentially with the size of the polynomial!).
* there are possibly many optimal Horner factorisations of a multivariate polynomial. one could easily adapt this approach to find all optimal Horner factorisations
* even an optimal Horner factorisation must not be the globally minimal representation of a polynomial. there are possibly better types of factorisations and techniques: e.g. "algebraic factorisation", "common subexpression elimination"
* there are multiple possible concepts of optimality (or minimality) of a polynomial
