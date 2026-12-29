Measured with ``multivar_horner`` at commit `05ae3c1 <https://github.com/jannikmi/multivar_horner/commit/05ae3c11211037f764cd81efbc5deb7eb71b28a3>`__, ``python 3.12.3``, ``numpy 2.6.0`` and ``sympy 1.14.0``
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
     - 1.5 µs
     - 1.1 µs
     - **0.53 µs**
     - 14 µs
   * - 3 variables, 56 monomials
     - 10,000
     - **0.33 ms**
     - 5.8 ms
     - 0.46 ms
     - 13 ms
   * - 6 variables, 924 monomials
     - 1
     - **1.8 µs**
     - 16 µs
     - 11 µs
     - 230 µs
   * - 6 variables, 924 monomials
     - 10,000
     - **2.3 ms**
     - 30 ms
     - 7.5 ms
     - 270 ms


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
     - 3,600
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
