Measured with ``multivar_horner 3.3.0``, ``python 3.12.3``, ``numpy 2.6.0`` and ``sympy 1.14.0``
on Intel(R) Xeon(R) Processor @ 2.30GHz (Linux).


.. list-table:: evaluation of a single point in µs
   :header-rows: 1

   * - variables
     - degree
     - monomials
     - multivar_horner
     - SymPy lambdify
     - SymPy horner + lambdify
     - NumPy
     - numpy.polynomial
   * - 1
     - 5
     - 6
     - 1.4
     - 0.25
     - 0.14
     - 2
     - 1.4
   * - 2
     - 3
     - 10
     - 1.4
     - 0.35
     - 0.18
     - 3.5
     - 7.1
   * - 3
     - 5
     - 56
     - 1.5
     - 1.1
     - 0.52
     - 7.6
     - 13
   * - 5
     - 4
     - 126
     - 1.5
     - 2.1
     - 1.1
     - 25
     -
   * - 6
     - 6
     - 924
     - 2
     - 16
     - 11
     - 280
     -
   * - 5
     - 8
     - 50
     - 1.6
     - 1.6
     - 1.1
     - 13
     -
   * - 6
     - 8
     - 200
     - 1.8
     - 4.3
     - 2.9
     - 57
     -


.. list-table:: evaluation of 10,000 points in ms
   :header-rows: 1

   * - variables
     - degree
     - monomials
     - multivar_horner
     - SymPy lambdify
     - SymPy horner + lambdify
     - NumPy
     - numpy.polynomial
   * - 1
     - 5
     - 6
     - 0.026
     - 1.5
     - 0.028
     - 3
     - 0.039
   * - 2
     - 3
     - 10
     - 0.046
     - 1.2
     - 0.069
     - 4.2
     - 0.15
   * - 3
     - 5
     - 56
     - 0.32
     - 5.5
     - 0.42
     - 12
     - 2.8
   * - 5
     - 4
     - 126
     - 0.49
     - 7.3
     - 0.96
     - 28
     -
   * - 6
     - 6
     - 924
     - 2.4
     - 28
     - 7.5
     - 270
     -
   * - 5
     - 8
     - 50
     - 1.8
     - 10
     - 4.9
     - 25
     -
   * - 6
     - 8
     - 200
     - 3.5
     - 18
     - 8.2
     - 58
     -


.. list-table:: setup time in ms
   :header-rows: 1

   * - variables
     - degree
     - monomials
     - multivar_horner
     - SymPy lambdify
     - SymPy horner + lambdify
     - NumPy
     - numpy.polynomial
   * - 1
     - 5
     - 6
     - 34
     - 4.2
     - 4.7
     - 0.039
     - 0.054
   * - 2
     - 3
     - 10
     - 41
     - 7.5
     - 12
     - 0.05
     - 0.083
   * - 3
     - 5
     - 56
     - 47
     - 30
     - 67
     - 0.038
     - 0.078
   * - 5
     - 4
     - 126
     - 68
     - 58
     - 250
     - 0.04
     -
   * - 6
     - 6
     - 924
     - 370
     - 500
     - 4,200
     - 0.069
     -
   * - 5
     - 8
     - 50
     - 57
     - 34
     - 160
     - 0.042
     -
   * - 6
     - 8
     - 200
     - 120
     - 91
     - 770
     - 0.072
     -


.. list-table:: amount of single point evaluations until the setup has paid off
   :header-rows: 1

   * - variables
     - degree
     - monomials
     - SymPy lambdify
     - SymPy horner + lambdify
     - NumPy
     - numpy.polynomial
   * - 1
     - 5
     - 6
     - never
     - never
     - 56,000
     - 5,000,000
   * - 2
     - 3
     - 10
     - never
     - never
     - 20,000
     - 7,200
   * - 3
     - 5
     - 56
     - never
     - never
     - 7,600
     - 4,000
   * - 5
     - 4
     - 126
     - 17,000
     - never
     - 2,900
     -
   * - 6
     - 6
     - 924
     - 1
     - 1
     - 1,300
     -
   * - 5
     - 8
     - 50
     - never
     - never
     - 4,900
     -
   * - 6
     - 8
     - 200
     - 12,000
     - 1
     - 2,200
     -


.. list-table:: amount of evaluations of 10,000 points until the setup has paid off
   :header-rows: 1

   * - variables
     - degree
     - monomials
     - SymPy lambdify
     - SymPy horner + lambdify
     - NumPy
     - numpy.polynomial
   * - 1
     - 5
     - 6
     - 21
     - 17,000
     - 12
     - 2,700
   * - 2
     - 3
     - 10
     - 30
     - 1,200
     - 10
     - 410
   * - 3
     - 5
     - 56
     - 4
     - 1
     - 4
     - 20
   * - 5
     - 4
     - 126
     - 2
     - 1
     - 3
     -
   * - 6
     - 6
     - 924
     - 1
     - 1
     - 2
     -
   * - 5
     - 8
     - 50
     - 3
     - 1
     - 3
     -
   * - 6
     - 8
     - 200
     - 2
     - 1
     - 3
     -
