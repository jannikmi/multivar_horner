Measured with ``multivar_horner`` at commit `18c6b04 <https://github.com/jannikmi/multivar_horner/commit/18c6b0442a73f235fe84d54098a5d427c942d969>`__, ``python 3.12.3``, ``numpy 2.6.0`` and ``sympy 1.14.0``
on Intel(R) Xeon(R) Processor @ 2.10GHz (Linux).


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
     - 2.5 µs
     - 1.8 µs
     - **0.77 µs**
     - 16 µs
   * - 3 variables, 56 monomials
     - 10,000
     - **0.42 ms**
     - 5.6 ms
     - 0.57 ms
     - 13 ms
   * - 6 variables, 924 monomials
     - 1
     - **3.7 µs**
     - 30 µs
     - 19 µs
     - 310 µs
   * - 6 variables, 924 monomials
     - 10,000
     - **4.6 ms**
     - 42 ms
     - 13 ms
     - 340 ms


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
     - 4,000
   * - 3 variables, 56 monomials
     - 10,000
     - 3
     - 1
     - 4
   * - 6 variables, 924 monomials
     - 1
     - 1
     - 1
     - 1,100
   * - 6 variables, 924 monomials
     - 10,000
     - 1
     - 1
     - 1
