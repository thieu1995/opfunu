"""Find and evaluate name-based benchmarks through one example."""

import argparse

from opfunu import get_all_name_based_functions


def main():
    benchmarks = {cls.__name__.lower(): cls for cls in get_all_name_based_functions()}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmarks", nargs="*", default=["Sphere", "Ackley02", "Rosenbrock"], metavar="BENCHMARK")
    parser.add_argument("--ndim", type=int, help="Set the dimension for each selected benchmark")
    parser.add_argument("--list", action="store_true", help="List all available class names")
    args = parser.parse_args()
    if args.list:
        print("\n".join(cls.__name__ for cls in benchmarks.values()))
        return

    for name in args.benchmarks:
        if name.lower() not in benchmarks:
            parser.error(f"unknown benchmark {name!r}. Use --list to see the available names.")
        cls = benchmarks[name.lower()]
        problem = cls()
        if args.ndim is not None:
            if not problem.is_ndim_compatible(args.ndim):
                parser.error(f"{cls.__name__} does not support ndim={args.ndim}")
            if problem.dim_changeable:
                problem = cls(ndim=args.ndim)

        x = problem.lb + 0.37 * (problem.ub - problem.lb)
        print(f"\n{cls.__name__} ({problem.ndim} variables)")
        print("Candidate:", x)
        print("Objective:", problem.evaluate(x))
        print("Known minimum:", problem.f_global)
        if problem.x_global is not None:
            print("Example optimal solution:", problem.x_global)


if __name__ == "__main__":
    main()
