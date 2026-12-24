Visualization
=============

.. _pareto-gallery:

Multi-objective plots
---------------------

Call ``plot_pareto_front()`` on a multi-objective benchmark to plot its
reference objectives. Call ``plot_pareto_set()`` for its reference decision
vectors. Both methods return a Matplotlib figure and accept a filename.
Use zero-based column indices to select a projection. The default is a scatter
plot for up to three selected columns and parallel coordinates for more
columns. Parallel coordinates normalize each column over all plotted points.

.. code-block:: python

   from opfunu.multi_objective import ZDT3
   from opfunu.multi_objective.cec2009 import UF8
   from opfunu.multi_objective.cec2018 import MaF4, MaF8
   from opfunu.multi_objective.cec2024 import MaOP7

   ZDT3().plot_pareto_front(filename="zdt3.png")
   UF8().plot_pareto_front()
   MaF4(n_obj=5).plot_pareto_front(kind="parallel")
   MaOP7(n_obj=8).plot_pareto_front(kind="pairs", objectives=(0, 1, 2, 7))
   MaF8(n_obj=5).plot_pareto_set()

Pass optimizer objective vectors through ``values`` to overlay them on the
reference front. For constrained problems, select feasible rows first. The
same argument displays candidates for benchmarks with no reference front.

.. code-block:: python

   import numpy as np

   from opfunu.multi_objective.cec2009 import CF6

   problem = CF6()
   rng = np.random.default_rng(42)
   X = rng.uniform(problem.lb, problem.ub, size=(100, problem.ndim))
   F, G, H = problem.evaluate_batch_with_constraints(X)
   feasible = np.all(G <= 1e-8, axis=1) & np.all(np.abs(H) <= 1e-8, axis=1)
   figure = problem.plot_pareto_front(values=F[feasible], filename="cf6.png")

Pareto gallery
~~~~~~~~~~~~~~

From the repository root, ``python -m examples.visualize.pareto_gallery --all``
saves these figures and one plot per built-in benchmark that provides a
default reference front.

.. list-table::
   :widths: 50 50

   * - .. image:: ../_static/pareto/zdt1-front.png
          :alt: ZDT1 two-objective front
     - .. image:: ../_static/pareto/zdt3-disconnected-front.png
          :alt: ZDT3 front with disconnected segments
   * - .. image:: ../_static/pareto/uf8-three-objective-front.png
          :alt: UF8 three-objective spherical front
     - .. image:: ../_static/pareto/cf6-feasible-candidates.png
          :alt: CF6 reference front and feasible candidates
   * - .. image:: ../_static/pareto/maf4-parallel-coordinates.png
          :alt: MaF4 front as parallel coordinates for five objectives
     - .. image:: ../_static/pareto/maop7-objective-pairs.png
          :alt: MaOP7 scatter matrix for four selected objectives
   * - .. image:: ../_static/pareto/maf8-decision-space.png
          :alt: MaF8 Pareto set inside its regular polygon
     - .. image:: ../_static/pareto/osy-feasible-candidates.png
          :alt: OSY feasible candidates in objective space

.. autofunction:: opfunu.multi_objective.plot_pareto_front

.. autofunction:: opfunu.multi_objective.plot_pareto_set

Inside Function
---------------

You can use our visualization module to draw our function.

Code::

	from opfunu.cec_based import F12010

	# Visualize opfunu function using method in object
	f0 = F12010()

	f0.plot_2d(selected_dims=(2, 3), n_points=300, ct_cmap="viridis", ct_levels=30, ct_alpha=0.7,
	           fixed_strategy="mean", fixed_values=None, title="Contour map of the F1 CEC 2010 function",
	           x_label=None, y_label=None, figsize=(10, 8), filename="2d-f12010", exts=(".png", ".pdf"), verbose=True)

	f0.plot_3d(selected_dims=(1, 6), n_points=500, ct_cmap="viridis", ct_levels=30, ct_alpha=0.7,
	           fixed_strategy="mean", fixed_values=None, title="3D visualization of the F1 CEC 2010 function",
	           x_label=None, y_label=None, figsize=(10, 8), filename="3d-f12010", exts=(".png", ".pdf"), verbose=True)

	## Visualize opfunu function using utility function
	from opfunu import draw_2d, draw_3d

	draw_2d(f0.evaluate, f0.lb, f0.ub, selected_dims=(2, 3), n_points=300)
	draw_3d(f0.evaluate, f0.lb, f0.ub, selected_dims=(2, 3), n_points=300)


Custom Function
---------------

You can also use our visualization module to draw your custom function.

Code::

	from opfunu import draw_2d, draw_3d

	## Define a custom function, for example. I will use mealpy problem as an example
	from mealpy import Problem, FloatVar
	import numpy as np

	# Our custom problem class
	class Squared(Problem):
	    def __init__(self, bounds=None, minmax="min", data=None, **kwargs):
	        self.data = data
	        super().__init__(bounds, minmax, **kwargs)

	    def obj_func(self, solution):
	        x = self.decode_solution(solution)["my_var"]
	        return np.sum(x ** 2)

	bound = FloatVar(lb=(-10., )*20, ub=(10., )*20, name="my_var")
	custom_squared = Squared(bounds=bound, minmax="min", data="Amazing", name="Squared")

	## Visualize function using utility function
	draw_2d(custom_squared.obj_func, custom_squared.lb, custom_squared.ub, selected_dims=(2, 3), n_points=300)
	draw_3d(custom_squared.obj_func, custom_squared.lb, custom_squared.ub, selected_dims=(2, 3), n_points=300)


.. toctree::
   :maxdepth: 4


.. toctree::
   :maxdepth: 4


.. toctree::
   :maxdepth: 4
