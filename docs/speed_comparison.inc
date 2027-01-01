Measured with ``multivar_horner`` at commit `7adbcb8 <https://github.com/jannikmi/multivar_horner/commit/7adbcb838b416ae41850f0cfaceb3bc252d3a8d9>`__, ``python 3.12.3``, ``numpy 2.5.5`` and ``sympy 1.14.0``
on Intel(R) Xeon(R) Processor @ 2.30GHz (Linux).


.. list-table:: evaluation time
   :header-rows: 1

   * - polynomial
     - query points
     - HornerMultivarPolynomial (this package)
     - SymPy lambdify
     - SymPy horner + lambdify
     - NumPy
   * - 3 variables, 56 monomials
     - 1
     - 1.4 µs
     - 1.1 µs
     - **0.53 µs**
     - 15 µs
   * - 3 variables, 56 monomials
     - 10,000
     - **0.3 ms**
     - 5.6 ms
     - 0.44 ms
     - 12 ms
   * - 6 variables, 924 monomials
     - 1
     - **1.8 µs**
     - 16 µs
     - 11 µs
     - 240 µs
   * - 6 variables, 924 monomials
     - 10,000
     - **2.4 ms**
     - 28 ms
     - 7.7 ms
     - 290 ms


.. list-table:: amount of evaluations until the setup of ``HornerMultivarPolynomial`` has paid off
   :header-rows: 1

   * - polynomial
     - query points
     - SymPy lambdify
     - SymPy horner + lambdify
     - NumPy
   * - 3 variables, 56 monomials
     - 1
     - never
     - never
     - 3,100
   * - 3 variables, 56 monomials
     - 10,000
     - 3
     - 1
     - 4
   * - 6 variables, 924 monomials
     - 1
     - 1
     - 1
     - 1,400
   * - 6 variables, 924 monomials
     - 10,000
     - 1
     - 1
     - 1
