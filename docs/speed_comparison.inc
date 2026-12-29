Measured with ``multivar_horner 3.3.0``, ``python 3.12.3``, ``numpy 2.6.0`` and ``sympy 1.14.0``
on Intel(R) Xeon(R) Processor @ 2.30GHz (Linux).


.. list-table:: evaluation time
   :header-rows: 1

   * - polynomial
     - query points
     - multivar_horner
     - SymPy lambdify
     - SymPy horner + lambdify
     - NumPy
   * - 3 variables, 56 monomials
     - 1
     - 1.7 µs
     - 1.1 µs
     - **0.53 µs**
     - 14 µs
   * - 3 variables, 56 monomials
     - 10,000
     - **0.35 ms**
     - 5.8 ms
     - 0.45 ms
     - 12 ms
   * - 6 variables, 924 monomials
     - 1
     - **2.1 µs**
     - 16 µs
     - 11 µs
     - 230 µs
   * - 6 variables, 924 monomials
     - 10,000
     - **2.5 ms**
     - 28 ms
     - 7.5 ms
     - 280 ms


.. list-table:: amount of evaluations until the setup of ``multivar_horner`` has paid off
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
     - 3,500
   * - 3 variables, 56 monomials
     - 10,000
     - 2
     - 1
     - 4
   * - 6 variables, 924 monomials
     - 1
     - 1
     - 1
     - 1,300
   * - 6 variables, 924 monomials
     - 10,000
     - 1
     - 1
     - 1
