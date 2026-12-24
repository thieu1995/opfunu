Multi-objective benchmarks
==========================

``opfunu.multi_objective`` provides continuous problems that minimize a vector
of objectives. ZDT1 and ZDT3 have two objectives and use 30 decision variables
by default. DTLZ2 defaults to three objectives and 12 variables. With
``DTLZ2(n_obj=m)``, the default number of variables is ``m + 9``.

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
methods. Decision variables for these three benchmarks lie in ``[0, 1]``.
Subclasses can implement ``_pareto_set(n_points)`` to supply reference
decisions, or ``_pareto_front(n_points)`` to supply reference objective values
directly.

Custom problems with constraints
--------------------------------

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
   :members: ZDT1, ZDT3

.. automodule:: opfunu.multi_objective.dtlz
   :members: DTLZ2

The benchmarks are defined in the original
`ZDT paper <https://doi.org/10.1162/106365600568202>`_ and
`DTLZ report <https://doi.org/10.3929/ethz-a-004284199>`_.
