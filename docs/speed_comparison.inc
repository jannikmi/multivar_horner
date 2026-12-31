Measured with ``multivar_horner`` at commit `fb6c970 <https://github.com/jannikmi/multivar_horner/commit/fb6c970fcc184a5718e65e9884a5bc16f039bfb8>`__, ``python 3.12.3``, ``numpy 2.5.5`` and ``sympy 1.14.0``
on Intel(R) Xeon(R) Processor @ 2.10GHz (Linux).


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
     - 1.7 µs
     - 1.4 µs
     - **0.63 µs**
     - 19 µs
   * - 3 variables, 56 monomials
     - 10,000
     - **0.38 ms**
     - 6.6 ms
     - 0.5 ms
     - 16 ms
   * - 6 variables, 924 monomials
     - 1
     - **2.1 µs**
     - 19 µs
     - 13 µs
     - 280 µs
   * - 6 variables, 924 monomials
     - 10,000
     - **2.6 ms**
     - 33 ms
     - 8.3 ms
     - 330 ms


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
     - 3,300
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
