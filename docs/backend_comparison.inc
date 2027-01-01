Measured with ``multivar_horner`` at commit `7ca3cd8 <https://github.com/jannikmi/multivar_horner/commit/7ca3cd8ebb16b128d97870c6fa8b9a7af411bbe8>`__, ``Python 3.12.10``, ``NumPy 2.5.5``, ``Numba 0.68.1`` and ``gcc (Rev11, Built by MSYS2 project) 15.2.0`` on AMD Ryzen 9 7940HX with Radeon Graphics (Windows 11).

.. list-table:: Multiplications per point and time to the first result (ms)
   :header-rows: 1

   * - Variables
     - Monomials
     - Canonical ops
     - Horner ops
     - Canonical (Numba)
     - Horner (Numba)
     - Horner (C)
   * - 3
     - 5
     - 14
     - 7
     - 0.13
     - 1.5
     - 420
   * - 3
     - 15
     - 66
     - 25
     - 0.13
     - 1.9
     - 420
   * - 3
     - 50
     - 304
     - 64
     - 0.15
     - 3.1
     - 430
   * - 3
     - 150
     - 1,350
     - 186
     - 0.15
     - 6.5
     - 450
   * - 3
     - 500
     - 6,681
     - 574
     - 0.2
     - 19
     - 580
   * - 3
     - 1,500
     - 31,634
     - 1,751
     - 0.32
     - 58
     - 920
   * - 3
     - 5,000
     - 157,564
     - 5,526
     - 0.78
     - 260
     - 2,300
   * - 5
     - 5
     - 10
     - 8
     - 0.13
     - 1.5
     - 420
   * - 5
     - 15
     - 35
     - 16
     - 0.13
     - 1.8
     - 420
   * - 5
     - 50
     - 260
     - 73
     - 0.14
     - 3.2
     - 430
   * - 5
     - 150
     - 1,131
     - 238
     - 0.17
     - 7.8
     - 470
   * - 5
     - 500
     - 3,752
     - 572
     - 0.22
     - 20
     - 580
   * - 5
     - 1,500
     - 15,051
     - 1,686
     - 0.4
     - 60
     - 1,000
   * - 5
     - 5,000
     - 74,874
     - 6,093
     - 0.99
     - 280
     - 2,900
