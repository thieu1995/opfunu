Multi-objective benchmarks
==========================

``opfunu.multi_objective`` provides continuous problems that minimize a vector
of objectives. ZDT1, ZDT2, and ZDT3 use 30 decision variables by default.
ZDT4 and ZDT6 use 10. DTLZ2 defaults to three objectives and 12 variables.
With ``DTLZ2(n_obj=m)``, the default number of variables is ``m + 9``.
BNH and OSY have two objectives and use fixed dimensions with inequality
constraints.

.. code-block:: python

   import numpy as np

   from opfunu import get_multi_objective_functions
   from opfunu.multi_objective import ZDT1

   problem = ZDT1(ndim=30)
   F = problem.evaluate(problem.lb)                         # (2,)
   batch = problem.evaluate_batch(np.stack([problem.lb, problem.ub]))  # (2, 2)
   decisions = problem.pareto_set(n_points=100)             # (100, 30)
   front = problem.pareto_front(n_points=100)                # (100, 2)
   benchmarks = get_multi_objective_functions(n_obj=2)

``pareto_set()`` samples optimal decisions. ``pareto_front()`` samples
optimal objective values. Both methods return ``None`` when the corresponding
reference data is unavailable. The reference samples do not increase
``n_fe``, which counts candidates evaluated through the public evaluation
methods. ZDT4 uses ``[0, 1]`` for its first variable and ``[-5, 5]`` for the
others. ZDT6 samples Pareto-optimal decisions along the first branch of its
first objective. OSY provides objective and constraint values.
Subclasses can implement ``_pareto_set(n_points)`` to supply reference
decisions, or ``_pareto_front(n_points)`` to supply reference objective values
directly.

Use ``plot_pareto_front()`` and ``plot_pareto_set()`` to turn those samples into
Matplotlib figures. See the :ref:`pareto-gallery` for two- and three-dimensional
scatter plots, parallel coordinates, and objective-pair plots.

The repository's ``examples.multi_objective_with_mealpy`` module shows how to
pass objective vectors to Mealpy's ``obj_weights`` and overlay feasible results
from several weight vectors on the reference front.

Custom problems with constraints
--------------------------------

For a built-in constrained benchmark, use the same evaluation API.

.. code-block:: python

   from opfunu.multi_objective import BNH

   problem = BNH()
   F, G, H = problem.evaluate_with_constraints([2.0, 1.0])

BNH and OSY return residuals in the units of their original constraints.

Implement ``_evaluate(X)`` to return an objective matrix of shape
``(N, n_obj)``, where each row of ``X`` contains one candidate. A constrained
benchmark can also implement ``_evaluate_constraints(X)``, returning separate
matrices for inequality residuals ``G <= 0`` and equality residuals
``H = 0``. An absent group can be returned as ``None``. The public result uses
an empty array for that group.

.. code-block:: python

   from opfunu.multi_objective import MultiObjectiveBenchmark

   class Example(MultiObjectiveBenchmark):
       def __init__(self):
           super().__init__(ndim=2, n_obj=2, bounds=(0, 1),
                            n_ieq_constr=1, n_eq_constr=1)

       def _evaluate(self, X):
           return X**2

       def _evaluate_constraints(self, X):
           G = X.sum(axis=1, keepdims=True) - 1
           H = X[:, :1] - X[:, 1:]
           return G, H

   problem = Example()
   result = problem.evaluate_with_constraints([0.4, 0.4])
   F, G, H = result

``evaluate_batch_with_constraints(X)`` returns the same three groups with
one row per candidate. Constrained problems with shared calculations can
override ``_evaluate_with_constraints(X)`` to return ``(F, G, H)`` in one pass.
The optimizer decides whether a candidate satisfies its search bounds and
which tolerance to use for equalities.

CEC 2009 competition
--------------------

The CEC 2009 suite consists of 10 unconstrained problems (UF1–UF10), 10
constrained problems (CF1–CF10), and three five-objective problems.
The UF problems default to 30 variables, the CF problems to 10, and
the five-objective problems to 30. The rotated DTLZ variants support 10
and 30 variables, matching the rotation data distributed with the suite.

.. code-block:: python

   from opfunu.multi_objective.cec2009 import CF6, WFG1_M5

   problem = CF6()
   decisions = problem.pareto_set(n_points=50)
   F, G, H = problem.evaluate_batch_with_constraints(decisions)
   five_objective_front = WFG1_M5().pareto_front(n_points=50)

CF6 and CF7 have two inequalities. The other CF problems have one.
The evaluator converts the competition's feasible convention into ``G <= 0``.
Use a floating-point tolerance when classifying points on constraint boundaries.
At the singularity ``f3 = 1`` in CF8–CF10, the Pareto pole ``(0, 0, 1)``
has zero residual and other candidates have infinite residual.
UF5 and CF1 have only 21 Pareto points and return up to that many.
The rotated DTLZ samplers use the portion of the spherical front attainable
within the published bounds. The WFG1_M5 sampler uses the analytic zero-distance
condition, which avoids roundoff magnification in the polynomial transform.

The formulas, bounds, and rotation data are defined in the competition's
`technical report <https://github.com/P-N-Suganthan/CEC2009-MOEA/blob/c0ca91ff9b36ea80813e2f1237174d657f815c52/PDF-Tech-Report.pdf>`_
and `reference archive <https://github.com/P-N-Suganthan/CEC2009-MOEA/blob/c0ca91ff9b36ea80813e2f1237174d657f815c52/CEC09-MOEA-Codes-of-Problems.rar>`_.

CEC 2018 MaF suite
------------------

MaF1–MaF15 can be configured with ``n_obj``. Most problems default to three
objectives. MaF8 and MaF9 default to ten objectives and always use two
decision variables. MaF14 and MaF15 use competition-sized groups of linked
variables, giving a fixed decision dimension for each objective count.

.. code-block:: python

   from opfunu.multi_objective.cec2018 import MaF4, MaF9

   problem = MaF4(n_obj=10)
   F = problem.evaluate_batch(problem.pareto_set(n_points=50))

   problem = MaF9(n_obj=10)
   F, G, H = problem.evaluate_with_constraints([1.5, 0.0])

The objectives follow the competition-era
`PlatEMO evaluators <https://github.com/BIMK/PlatEMO/tree/f1831555098417abd2dc4927158e96227da4a6d2/Problems/MaF>`_,
including the biased shape in MaF5 and the angular transformation in MaF6.
MaF9 exposes an inequality for the exclusion regions described in the
`CEC 2018 technical report <https://dora.dmu.ac.uk/bitstream/handle/2086/15157/TR-CEC2018-MaOO-Competition.pdf>`_.
It evaluates the supplied decision and returns a positive residual in an
excluded region. The polygon intersections use a linear solve for numerical
stability, including when a polygon edge is nearly vertical.

CEC 2024 MaOP suite
-------------------

MaOP1–MaOP10 use three objectives by default and ``n_obj + 4`` decision
variables. Candidates are bounded by ``[0, 1]``. Batch evaluation applies the
competition's single-candidate calculation independently to each row.
``pareto_front()`` samples the published reference tables for 3, 5, 8, and
10 objectives. Other objective counts return ``None`` for the front.
The competition tables supply objective vectors, so ``pareto_set()``
returns ``None`` for this suite.

.. code-block:: python

   from opfunu.multi_objective.cec2024 import MaOP7

   problem = MaOP7(n_obj=8, ndim=12)
   F = problem.evaluate_batch([problem.lb, problem.ub])
   reference = problem.pareto_front(n_points=100)

The `organizers' repository <https://github.com/SichenTao/CEC2024-Competition-MOP-Benchmark-Suite/tree/3f15cc728f52f5864577b75d19feb7e140eb6d48/MaOP>`_
contains the MATLAB evaluators and the reference front tables.

LSMOP
-----

LSMOP1–LSMOP9 use uneven groups of linked distance variables and support two
or more objectives. The default configuration follows the original MATLAB
evaluator. It starts with 100 distance variables per objective, rounds the
group allocations to integers, then rounds up to complete subcomponents and
adds ``n_obj - 1`` position variables.
For example, the default three-objective configuration has 307 variables.
``nk`` sets the number of subcomponents per group and defaults to five.

Use ``variant="platemo"`` with ``ndim`` to match a PlatEMO experiment. That
variant keeps the requested decision dimension, rounds each subcomponent
size down, and leaves any unused tail coordinates inactive. Both variants
follow the MATLAB evaluators' one-based full-vector indices in the linkage.
Dimension-filtered catalog queries use the original grouping with five
subcomponents.

.. code-block:: python

   from opfunu.multi_objective.lsmop import LSMOP7, LSMOP9

   problem = LSMOP7(n_obj=6)
   decisions = problem.pareto_set(n_points=50)
   F = problem.evaluate_batch(decisions)

   problem = LSMOP9(ndim=300, n_obj=3, variant="platemo")
   reference = problem.pareto_front(n_points=100)

The reference fronts are linear for LSMOP1–LSMOP4, spherical for LSMOP5–LSMOP8,
and disconnected for LSMOP9. For LSMOP3, LSMOP6, and LSMOP7, ``pareto_set()``
samples the part of the reference front where the Rosenbrock optima can be
reached within the decision bounds.

See the `paper <https://doi.org/10.1109/TCYB.2016.2600577>`_,
`supplement <http://www.soft-computing.de/supplementary_checked.pdf>`_,
`original MATLAB archive <http://www.soft-computing.de/LSMOP_Matlab.rar>`_,
and `LSMOP evaluators in PlatEMO <https://github.com/BIMK/PlatEMO/tree/d0427d9f294ab40aef3860ff89ac1a255405636f/PlatEMO/Problems/Multi-objective%20optimization/LSMOP>`_.
The numerical fixtures can be regenerated with MATLAB by running
``generate_lsmop_data(original_dir, platemo_dir, output)`` from ``tests``.
Pass the extracted ``LSMOP_Matlab`` and ``PlatEMO`` directories.
The SHA-256 of the original archive is
``5b3a689b9837fe361329f4445b200e06a293a3fe1010851ec1b20a0fc75384f1``.

ZCAT
----

ZCAT1–ZCAT20 scale in both the number of objectives and decision variables.
The defaults are three objectives and ten variables per objective.
The four settings below follow the authors' evaluator.

* ``complicated_ps`` enables the published nonlinear decision-variable linkage.
  Setting it to ``False`` uses the constant distance-variable target ``0.221``
  in normalized coordinates.
* ``level`` selects a distance function from 1 to 6.
* ``bias`` applies the paper's power transformation to the distance residuals.
* ``imbalance`` selects alternating distance functions for odd and even
  objectives and takes precedence over ``level``.

``pareto_set()`` samples analytic optimal decisions, and the disconnected
fronts use the interval endpoints in the authors' supplement. ZCAT13
reflects those intervals around ``0.5`` to match its inverted objectives.

.. code-block:: python

   from opfunu.multi_objective.zcat import ZCAT11

   problem = ZCAT11(ndim=50, n_obj=5, level=3)
   decisions = problem.pareto_set(n_points=200)
   F = problem.evaluate_batch(decisions)
   figure = problem.plot_pareto_front(objectives=(0, 1, 4))

Reference. S. Zapotecas-Martínez, C. A. Coello Coello, H. E. Aguirre, and K. Tanaka (2023),
`Challenging test problems for multi- and many-objective optimization <https://doi.org/10.1016/j.swevo.2023.101350>`_,
*Swarm and Evolutionary Computation*, 81, 101350.
Numerical tests use the `authors' C evaluator <https://github.com/evo-mx/ZCAT/tree/108fc3687b3e5cb54643b50bb264133c541b4ed3/src>`_.

HYL
---

HYL1–HYL5 have two to four objectives and demonstrate how multiple decisions
can map to the same point on the Pareto front. The Pareto sets include
bands, disconnected strips, and polygonal prisms. Plotting the objective
space and decision space helps show the difference.

.. code-block:: python

   from opfunu.multi_objective.hyl import HYL3

   problem = HYL3()
   objective_figure = problem.plot_pareto_front()
   decision_figure = problem.plot_pareto_set()

Reference. H. Ishibuchi, Y. Peng, and L. M. Pang (2022),
`Multi-Modal Multi-Objective Test Problems with an Infinite Number of Equivalent Pareto Sets <https://doi.org/10.1109/CEC55065.2022.9870307>`_,
*IEEE Congress on Evolutionary Computation*.
Numerical tests use the `HYL classes contributed by Yiming Peng <https://github.com/BIMK/PlatEMO/tree/ed96f505722f0559a702db02462c9823fb7345e3/PlatEMO/Problems/Multi-objective%20optimization/HYL>`_.

DOSSIER diagnostics
-------------------

These are the five continuous diagnostics evaluated in the 2026 study.
Each decision variable has a corresponding objective. The default is
100 variables and objectives, with decision bounds of ``[0, 100]``.
The original scores are maximized. Opfunu returns their negatives so that
the benchmark uses the library's minimization API.
Multi-path Exploration starts at the first maximum and keeps a non-increasing
run, including ties, as in the original evaluator.

.. code-block:: python

   from opfunu.multi_objective.dossier import AntagonisticContradictoryObjectives

   problem = AntagonisticContradictoryObjectives(n_obj=100)
   F = problem.evaluate(problem.ub / 2)
   front = problem.pareto_front(n_points=200)

References. S. Shahbandegan, J. G. Hernandez, and E. Dolson (2026),
`The impact of objective interactions on the performance of massive objective optimization algorithms <https://arxiv.org/abs/2607.13377v1>`_,
defines the scoring equations in Section II-A and gives examples in Table I.
The suite originates in Hernandez, Lalejini, and Ofria's
`A suite of diagnostic metrics for characterizing selection schemes <https://arxiv.org/abs/2204.13839>`_.
The `original C++ evaluator <https://github.com/jgh9094/ECJ-2023-Suite-Of-Diagnostic-Metrics-For-Characterizing-Selection-Schemes/blob/83b9409eac287aff0e6b183821a8e8d7de7fd630/Source/diagnostic.h>`_
provides Exploitation Rate, Multi-path Exploration, and Contradictory Objectives.

API reference
-------------

.. autoclass:: opfunu.multi_objective.MultiObjectiveBenchmark
   :members:

.. autoclass:: opfunu.multi_objective.EvaluationResult

.. autofunction:: opfunu.multi_objective.get_multi_objective_functions

.. automodule:: opfunu.multi_objective.zdt
   :members: ZDT1, ZDT2, ZDT3, ZDT4, ZDT6

.. automodule:: opfunu.multi_objective.dtlz
   :members: DTLZ2

.. automodule:: opfunu.multi_objective.constrained
   :members: BNH, OSY

.. automodule:: opfunu.multi_objective.cec2009.unconstrained
   :members:

.. automodule:: opfunu.multi_objective.cec2009.constrained
   :members:

.. automodule:: opfunu.multi_objective.cec2009.many_objective
   :members:

.. automodule:: opfunu.multi_objective.cec2018.dtlz_based
   :members:

.. automodule:: opfunu.multi_objective.cec2018.geometric
   :members:

.. automodule:: opfunu.multi_objective.cec2018.wfg_based
   :members:

.. automodule:: opfunu.multi_objective.cec2018.large_scale
   :members:

.. automodule:: opfunu.multi_objective.cec2024.linked
   :members:

.. automodule:: opfunu.multi_objective.cec2024.paired
   :members:

.. automodule:: opfunu.multi_objective.lsmop
   :members:

.. automodule:: opfunu.multi_objective.zcat
   :members:

.. automodule:: opfunu.multi_objective.hyl
   :members:

.. automodule:: opfunu.multi_objective.dossier
   :members:

The benchmarks are defined in the original
`ZDT paper <https://doi.org/10.1162/106365600568202>`_,
`DTLZ report <https://doi.org/10.3929/ethz-a-004284199>`_,
Binh and Korn's *MOBES: A multiobjective evolution strategy for constrained
optimization problems* (1997), and
`Osyczka and Kundu's paper <https://doi.org/10.1007/BF01743536>`_.
