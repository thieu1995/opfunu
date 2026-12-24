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

The benchmarks are defined in the original
`ZDT paper <https://doi.org/10.1162/106365600568202>`_,
`DTLZ report <https://doi.org/10.3929/ethz-a-004284199>`_,
Binh and Korn's *MOBES: A multiobjective evolution strategy for constrained
optimization problems* (1997), and
`Osyczka and Kundu's paper <https://doi.org/10.1007/BF01743536>`_.
