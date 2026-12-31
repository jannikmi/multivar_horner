=====
About
=====


.. include:: ./badges.rst

``multivar_horner`` is a python package implementing a multivariate `Horner scheme ("Horner's method", "Horner's rule") <https://en.wikipedia.org/wiki/Horner%27s_method>`__:cite:`horner1819xxi`  for efficiently evaluating multivariate polynomials.

For an explanation of multivariate Horner factorisations and the terminology used here refer to e.g. `Greedy algorithms for optimizing multivariate Horner schemes <https://dl.acm.org/doi/pdf/10.1145/980175.980179>`__ :cite:`ceberio2004greedy`

A given input polynomial in canonical form (or normal form) is being factorised by trying three deterministic greedy strategies—most-common factor :cite:`ceberio2004greedy`, highest immediate multiplication savings, and a factor-reuse-aware variant—and keeping the factorisation tree with the fewest multiplications (counting each unique factor once).
The resulting Horner factorisation requires less operations for evaluation and is being computed by growing a "Horner Factorisation Tree".
When the polynomial is fully factorized (= all leaves cannot be factorised any more), the instructions for evaluating the polynomial are being compiled to C.
Without a C compiler, and for complex query points, a computational "recipe" (stored internally as ``numpy`` arrays) is being used instead.
``Numba`` just in time compiled functions operating on these arrays make this fast.
All factors appearing in the factorisation are being evaluated only once (reusing computed values).

**Pros:**

 * computationally efficient representation of a multivariate polynomial in the sense of space and time complexity of the evaluation
 * less roundoff errors :cite:`pena2000multivariate,pena2000multivariate2`
 * lower error propagation, because of fewer operations :cite:`ceberio2004greedy`


**Cons:**

 * increased initial computational requirements and memory to find and then store the factorisation


The impact of computing Horner factorisations has been evaluated in the :ref:`comparison with SymPy and NumPy <benchmarks>`.

With this package it is also possible to represent polynomials in :ref:`canonical form <canonical_usage>` and to search for an :ref:`optimal Horner factorisation <optimal_usage>`.


Also see:
`GitHub <https://github.com/jannikmi/multivar_horner>`__,
`PyPI <https://pypi.python.org/pypi/multivar_horner/>`__,
`arXiv paper <https://arxiv.org/abs/2007.13152>`__



Dependencies
------------

See the :ref:`supported environments <supported_environments>`.



License
-------

``multivar_horner`` is distributed under the terms of the MIT license
(see `LICENSE <https://github.com/jannikmi/multivar_horner/blob/master/LICENSE>`__).



Benchmarks
----------

The benchmarks are described on a separate page: :ref:`comparison with SymPy and NumPy <benchmarks>`.

.. published links point to the following two sections -> do not remove or rename them


Which method to use
^^^^^^^^^^^^^^^^^^^

See the :ref:`recommendations for each use case <which_method>`.


Speed compared to SymPy and NumPy
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

See the :ref:`speed comparison <speed_comparison>`.



Related work
------------

This package has been created due to the recent advances in multivariate polynomial interpolation :cite:`Hecht1,Hecht2`.
High dimensional interpolants of large degrees create the demand for evaluating multivariate polynomials computationally efficient and numerically stable.

:cite:`carnicer1990evaluation` shows how factorisation trees can be used to evaluate multivariate polynomials and their derivatives.

In :cite:`kuipers2013improving` Monte Carlo tree search has been used to find more performant factorisations than with greedy heuristics.

Other representations of polynomials are being presented, among others, in :cite:`LeeFactorization2013,leiserson2010efficient`.




Future work
-----------

Ideas for possible improvements which are not (yet) tracked as
`GitHub issues <https://github.com/jannikmi/multivar_horner/issues>`__.
Concrete open tasks and known bugs are listed there.
Contributions are welcome, please refer to the :ref:`contribution guidelines <contributing>`.


Tests
^^^^^

* improve test coverage in general


``HornerMultivarPolynomial``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* optimise the space requirement: use the structure of the factorisation tree to reuse storage space
  (cf. register allocation by graph colouring in compiler construction).
* the evaluation of subtrees is independent and could theoretically be done in parallel.
  This is probably not worth the effort; evaluating multiple polynomials in parallel is more reasonable.
* avoid copy operations for accessing the values of ``x`` in the ``numpy+numba`` fallback evaluation ("copy recipe").
  Inserting ``x`` into the value array causes operations as well and complicates the address assignment.
* reuse the values of evaluated monomial factors for evaluating other factors containing them ("factor factorisation").
  With prime number based "Goedel IDs" as factor IDs, the ID of a monomial is the product of the IDs of its scalar factors,
  and the largest contained factor corresponds to the largest divisor among all factor IDs.
  An option to skip this optimisation would save build time.
  Note: this has been implemented in earlier versions, but caused errors in rare cases and was removed in version 2.0.0.



Citing
------

If you use ``multivar_horner`` in your research, please cite the accompanying paper in the Journal of Open Source Software:

    Michelfeit, J., (2020). multivar_horner: A Python package for computing Horner factorisations of multivariate polynomials.
    Journal of Open Source Software, 5(54), 2392, https://doi.org/10.21105/joss.02392

.. code-block:: bibtex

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

The citation metadata is also available in the machine readable
`CITATION.cff <https://github.com/jannikmi/multivar_horner/blob/master/CITATION.cff>`__ file
(on GitHub: "Cite this repository" in the sidebar).
Please mention the version of ``multivar_horner`` you used.


Contact
--------


Tell me if and how your are using this package. This encourages me to develop and test it further.

Most certainly there is stuff I missed, things I could have optimized even further or explained more clearly, etc.
I would be really glad to get some feedback.

If you encounter any bugs, have suggestions etc. do not hesitate to **open an Issue** or **add a Pull Requests** on Git.
Please refer to the :ref:`contribution guidelines <contributing>`


Acknowledgements
----------------

Thanks to:

`Steve <https://github.com/elcorto>`__ for valuable feedback and writing tests.
