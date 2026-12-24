# Version 1.1.0

Opfunu 1.1.0 adds **75 name-based benchmarks**, improves numerical agreement
with the CEC competition references, and makes repeated CEC initialization faster.
This release supports Python 3.8 and later.

## New benchmarks

- Added 75 functions to `opfunu.name_based`, including Sphere, Rastrigin,
  Rosenbrock, Powell, Trid, and the Shekel family. The library now exposes
  200 name-based and 196 CEC benchmark classes.
- The new classes use the existing Opfunu API for evaluating candidates,
  inspecting bounds, and retrieving known optima.

## Benchmark accuracy

- Corrected formulas, transformations, and composition parameters in CEC 2013,
  2017, 2019, and 2022 against the competition implementations.
- Corrected CEC 2019 F2 (Inverse Hilbert) and F3 (Lennard-Jones). Both now expose
  feasible solutions that evaluate to the official optimum of 1 within numerical
  tolerance.
- Treated the default bounds of CEC 2005 F7 and F25 as initialization ranges.
  Corrected the Meyer optimum and bounds, handled single-element elliptic inputs,
  and aligned the Zakharov, Schaffer F7, and Lunacek operators with CEC.

## Performance and reliability

- Reused parsed CEC data across benchmark instances. Dimension lookups use class
  metadata and avoid opening data files.
- Loaded bundled data directly from the installed package without `pkg_resources`.
- Isolated the random generator of CEC 2008 F7 (FastFractal) while preserving its
  reproducible objective values.

## Upgrading from 1.0.4

- Python 3.7 support has ended.
- CEC 2017 retains its public class names. Those classes now load the original
  competition data and biases, so results from older releases may differ.
- CEC 2008 F7 now returns `None` for `x_global` and `f_global` because its
  global optimum has not been published.
- Invalid CEC dimensions raise `ValueError`. Missing benchmark data raises
  `FileNotFoundError`.

## Testing and packaging

- Added numerical reference and regression tests, including the modified
  Schwefel folding case and checks for known optima.
- Updated GitHub Actions to test Python 3.8–3.15 and validate the wheel and source
  distribution. CI uses private temporary directories and requires a patched
  pytest version on Python 3.10 and later.

---------------------------------------------------------------------

# Version 1.0.4

+ Fix p value in F10 and F17 of CEC-2017
+ Add plot_latex to Benchmark class.
+ User can use draw_latex from opfunu to draw their latex equation.
+ Update examples for draw latex function

---------------------------------------------------------------------

# Version 1.0.3

+ Optimized katsuura_func performance, at 1M ndim > 80x speedup
+ Add plot_2d, plot_3d to Benchmark class.
+ User can use draw_2d, draw_3d from opfunu to draw their function.
+ Add tutorial on how to integrate with other optimization frameworks like Mealpy, Opytimizer, Niapy
+ Update examples and update documentations
+ Update citation and paper (Got published at Journal of Open Research Software)

---------------------------------------------------------------------

# Version 1.0.2

+ Fix modified_schwefel_func() in operator.py
+ Fix Mishra07 function that has no method factorial
+ Fix Dolan function has wrong default dim
+ Fix ndim property in Benchmark class
+ Fix typo pi function in OddSquare class
+ Fix LennardJones class with specified ndim
+ Fix CEC2021 F2 has abnormal optimal value
+ Fix bug in F8 function CEC2020
+ Update docs
+ Update README and workflows.

---------------------------------------------------------------------

# Version 1.0.1

+ Add all normal functions in name_based module (From A to Z)
+ Fix bug exit() program
+ Delete all old CEC module
+ Delete type_based module
+ Delete dimension_based module
+ Delete mealpy dependency
+ Update docs, examples and tests

---------------------------------------------------------------------

# Version 1.0.0

+ Refactoring project with 1 abstract class: Benchmark
+ Two sub-packages: name_based and cec_based
+ In name_based package contains all letter modules in order of the alphabet
+ In cec_based package contains all CEC competition modules from years: 2005, 2008, 2010, 2013, 2014, 2015, 2017, 
  2019, 2020, 2021, 2022


---------------------------------------------------------------------

# Version 0.8.0

+ Update author's repo
+ Add constrained CEC-2020
+ Update test cases for CEC-2020


---------------------------------------------------------------------

# Version 0.7.1

+ Update license and requirements environemnt
+ Fix template document


---------------------------------------------------------------------


# Version 0.7.0

+ Update documents
+ Fix some bugs in CEC-2010, 2013, 2015
+ Fix some bugs in CEC basic version
+ Update examples


---------------------------------------------------------------------


# Version 0.6.7

+ Fix some bugs in CEC-2014 no-bias


---------------------------------------------------------------------

# Version 0.6.6

+ Add CEC-2014 without support data


---------------------------------------------------------------------

# Version 0.6.5

+ Fix some bugs in CEC-2013
+ Add CEC-2013 without support data


---------------------------------------------------------------------

# Version 0.6.3

+ Fix some bugs in library introduction
        
---------------------------------------------------------------------

# Version 0.6.2

+ Add CEC-2013 with support data
  
        
---------------------------------------------------------------------

# Version 0.6.1

+ Fix some bugs in CEC-2014
+ Add CEC-2015
+ Update references


        
---------------------------------------------------------------------


# Version 0.6.0

+ Add CEC-2005, CEC-2008, CEC-2010, CEC-2014 with support data
+ Update more documents (references paper)
+ Add examples with test functions
   
        
---------------------------------------------------------------------


# Version 0.5.1

+ Add CEC-2005 with support data
+ Add documents
 
        
---------------------------------------------------------------------

# Version 0.4.3

+ Fix minor error in some functions

    
---------------------------------------------------------------------

# Version 0.4.2

+ Update information and library



---------------------------------------------------------------------


# Version 0.4.1

+ Add cec2014 without support data

    
---------------------------------------------------------------------


# Version 0.3.1

+ Split project into 2 sub-packages: dimension_based and type_based
+ dimension_based has 4 modules: benchmark1d, benchmark2d, benchmark3d, and benchmarknd
+ type_based has 2 modules: uni_modal and multi_modal
    
---------------------------------------------------------------------

# Version 0.2.1

+ Split project into 4 modules: benchmark1d, benchmark2d, benchmark3d, and benchmarknd 

---------------------------------------------------------------------

# Version 0.2.0 

+ Split project into 2 modules: benchmark2d and benchmarknd 

---------------------------------------------------------------------

# Version 0.1.2

+ Add more functions to class Functions


---------------------------------------------------------------------

# Version 0.1.1 (First version)

+ Add project, some functions


