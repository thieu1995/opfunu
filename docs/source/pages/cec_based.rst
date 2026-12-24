opfunu.cec\_based package
=========================

.. _cec-examples:

Examples
--------

The `examples index <https://github.com/thieu1995/opfunu/tree/master/examples>`_
lists a runnable script for each CEC suite. Run the scripts from the
repository root. These commands cover the suites with fixed dimensions,
multiple minimizers, or special evaluation behavior.

.. code-block:: bash

   python -m examples.cec_based.cec2013_lsgo
   python -m examples.cec_based.cec2025
   python -m examples.cec_based.cec2026
   python -m examples.cec_based.cec2026_gnbg

To evaluate a candidate in your own program, use a one-dimensional vector
with ``problem.ndim`` entries. ``create_solution()`` samples a candidate
from the problem's bounds.

.. code-block:: python

   from opfunu.cec_based.cec2026_gnbg import F12026GNBG

   problem = F12026GNBG()
   candidate = problem.create_solution()
   print(problem.evaluate(candidate))

The GNBG-III script also shows how to seed F23's noise and observe F24's
first landscape shift. For CEC problems with more than one objective,
see :doc:`multi_objective`.

opfunu.cec\_based.cec module
----------------------------

.. automodule:: opfunu.cec_based.cec
   :members:
   :undoc-members:
   :show-inheritance:

opfunu.cec\_based.cec2005 module
--------------------------------

.. automodule:: opfunu.cec_based.cec2005
   :members:
   :undoc-members:
   :show-inheritance:

opfunu.cec\_based.cec2008 module
--------------------------------

.. automodule:: opfunu.cec_based.cec2008
   :members:
   :undoc-members:
   :show-inheritance:

opfunu.cec\_based.cec2010 module
--------------------------------

.. automodule:: opfunu.cec_based.cec2010
   :members:
   :undoc-members:
   :show-inheritance:

opfunu.cec\_based.cec2013 module
--------------------------------

.. automodule:: opfunu.cec_based.cec2013
   :members:
   :undoc-members:
   :show-inheritance:

CEC 2013 Large-Scale Global Optimization
----------------------------------------

The CEC 2013 LSGO suite defines 15 single-objective minimization problems.
F13 and F14 each use 905 variables, with five shared variables between
adjacent groups. The other functions each use 1,000 variables. The
``LSGO`` suffix identifies these classes in the CEC catalog.

.. code-block:: python

   from opfunu.cec_based.cec2013_lsgo import F132013LSGO

   problem = F132013LSGO()
   value = problem.evaluate(problem.x_global)  # 0.0

F14 assigns conflicting shifts to the shared variables. The individual
group minima cannot all be attained together, and the global minimizer
and its objective value are unknown (``x_global`` and ``f_global`` are
``None``).

The search bounds follow the
`technical report <https://gitlab.com/daniel.molina/lsgo_cec2013_benchmarks/-/blob/295e6cdf559a7754d1b40e49c5403c3e4a54a270/cec2013-lsgo-benchmark-tech-report.pdf>`_
and the MATLAB competition driver. The numerical tests use values
generated with the original C++ evaluator and data, available in the
`reference archive <https://gitlab.com/daniel.molina/lsgo_cec2013_benchmarks/-/tree/295e6cdf559a7754d1b40e49c5403c3e4a54a270/cpp>`_.
To regenerate the packaged data and test values, extract the reference
and run ``python tests/cec_based/_generate_cec2013_lsgo_data.py /path/to/cpp``
with a C++14 compiler and NumPy installed.

.. automodule:: opfunu.cec_based.cec2013_lsgo
   :members:
   :show-inheritance:

opfunu.cec\_based.cec2014 module
--------------------------------

.. automodule:: opfunu.cec_based.cec2014
   :members:
   :undoc-members:
   :show-inheritance:

opfunu.cec\_based.cec2015 module
--------------------------------

.. automodule:: opfunu.cec_based.cec2015
   :members:
   :undoc-members:
   :show-inheritance:

opfunu.cec\_based.cec2017 module
--------------------------------

.. automodule:: opfunu.cec_based.cec2017
   :members:
   :undoc-members:
   :show-inheritance:

opfunu.cec\_based.cec2019 module
--------------------------------

.. automodule:: opfunu.cec_based.cec2019
   :members:
   :undoc-members:
   :show-inheritance:

opfunu.cec\_based.cec2020 module
--------------------------------

.. automodule:: opfunu.cec_based.cec2020
   :members:
   :undoc-members:
   :show-inheritance:

opfunu.cec\_based.cec2021 module
--------------------------------

.. automodule:: opfunu.cec_based.cec2021
   :members:
   :undoc-members:
   :show-inheritance:

opfunu.cec\_based.cec2022 module
--------------------------------

.. automodule:: opfunu.cec_based.cec2022
   :members:
   :undoc-members:
   :show-inheritance:

CEC 2025 GNBG-II
-----------------

GNBG-II defines 24 single-objective minimization problems for the IEEE CEC
and GECCO 2025 competitions. The official instances have 30 variables
bounded by ``[-100, 100]``. F1–F6 are unimodal. F7–F15 are multimodal with
one component, and F16–F24 have multiple components.

.. code-block:: python

   from opfunu.cec_based.cec2025 import F242025

   problem = F242025()
   value = problem.evaluate(problem.x_global)
   minima = problem.global_minima

``x_global`` is the minimizer recorded in the instance data. ``global_minima``
also returns the centers of other components tied at ``f_global``. The
competition's acceptance threshold is available as ``epsilon``. ``max_evals``
is 500,000 for F1–F15 and 1,000,000 for F16–F24. ``n_fe`` counts evaluated
candidates.

See the `GNBG paper <https://arxiv.org/abs/2312.07083>`_, the
`GNBG-II competition paper <https://doi.org/10.1145/3712255.3734271>`_, and
the `official MATLAB archive <https://github.com/rohitsalgotra/GNBG-II/blob/6b4d94bbffbccc9d6966effdc0977aab2210308b/GNBG%20II-%20Instance.MATLAB.zip>`_.
The archive SHA-256 is
``a4f73e6a2b780baa3ea156eedcd0b5adb6b45dd9ebc031187ee83b3e444914e6``.
To regenerate packaged parameters, run
``python tests/cec_based/_generate_cec2025_data.py /path/to/official_matlab``
with SciPy installed. To regenerate test values, run
``generate_cec2025_reference(reference, output)`` in MATLAB from
``tests/cec_based``. Use the extracted archive directory for ``reference``
and the fixture path ``cec2025_reference.json`` for ``output``.

.. automodule:: opfunu.cec_based.cec2025
   :members:
   :show-inheritance:

CEC 2026 Niching
----------------

The IEEE CEC 2026 competition on benchmarking niching methods for
multimodal optimization defines 16 single-objective problems. Each is
available in dimensions 2, 5, 10, and 20, with instances numbered 1
through 15. The default case has 10 dimensions and uses instance 1.

.. code-block:: python

   from opfunu.cec_based import F12026

   problem = F12026(ndim=5, instance=7)
   value = problem.evaluate(problem.x_global)
   minima = problem.global_minima

``x_global`` is one known minimizer. ``global_minima`` gives every known
minimizer as rows of an array. The competition budget is available as
``max_evals``, and ``n_fe`` counts calls that evaluate a candidate.

The instance data and reference test values were generated using the
Python evaluator published by the
`IEEE CIS Task Force on Multimodal Optimization <https://sites.google.com/view/tf-mmo/activities/competitions/mmocec2026>`_.
The dimensions, instances, and budget are described in the
`competition report <https://doi.org/10.5281/zenodo.19466241>`_.
To regenerate the data and test values, run
``python tests/cec_based/_generate_cec2026_data.py /path/to/python_code``
with the official Python archive extracted and its NumPy, pandas, SciPy,
and openpyxl dependencies installed. The reference archive SHA-256 is
``58992150205248af70cc764923faf167a1864cf358a0db720752fe1281cbb0d1``.

.. automodule:: opfunu.cec_based.cec2026
   :members:
   :show-inheritance:

CEC 2026 GNBG-III
------------------

The 24 GNBG-III problems have 30 variables in ``[-100, 100]`` and a
competition budget of 500,000 evaluations. The CEC catalog uses the
class names ``F12026GNBG`` through ``F242026GNBG``.

.. code-block:: python

   from opfunu.cec_based.cec2026_gnbg import F242026GNBG

   problem = F242026GNBG(seed=42)
   value = problem.evaluate(problem.x_global)
   minima = problem.global_minima

F23 adds independent Gaussian noise with standard deviation ``0.001`` to
each objective observation. Its ``x_global``, ``global_minima``, and
``f_global`` describe the underlying noise-free objective. F24 shifts all
component centers with Gaussian displacements of standard deviation ``15``
before the next evaluation after each 20,000 completed evaluations. The
shifted centers are clipped to ``[-80, 80]``. ``x_global`` and
``global_minima`` reflect the current landscape. Both problems accept
``seed`` for their instance-local NumPy random generator.

See Salgotra, Deb, and Gandomi's *GNBG-III: A Property-Aware Benchmark
Suite for Diagnosing Continuous Black-Box Optimizers*, GECCO Companion
2026, pp. 1507–1510, and the
`GNBG-III MATLAB reference <https://github.com/rohitsalgotra/GNBG-III/blob/32f9617e06ff4c29464ce406865166a207c73cfa/GNBG-III-Matlab.zip>`_.
The archive SHA-256 is
``0a3e396d6c11e51089417f85a878c3e915c9da435cfa6050b0d5508efd90cbed``.
Run ``python -m tests.cec_based._generate_cec2026_gnbg_data`` with the
extracted ``GNBG_III_Benchmarks`` directory to regenerate the packaged data.
Run ``generate_cec2026_gnbg_reference(reference, output)`` in MATLAB from
``tests/cec_based`` to regenerate the fixtures. Use the extracted
``GNBG-III-Matlab`` directory for ``reference`` and
``cec2026_gnbg_reference.json`` for ``output``.

.. automodule:: opfunu.cec_based.cec2026_gnbg
   :members:
   :show-inheritance:
