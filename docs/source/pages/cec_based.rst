opfunu.cec\_based package
=========================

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
