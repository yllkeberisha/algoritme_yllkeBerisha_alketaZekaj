"""Turn .seq files (one route per line, oriented streets) into validated solution files.
Run from the repository root: python AA-Gara/sintetike/write_solution.py j k"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from clipp.parser import parse_instance
from clipp.hybrid import HybridSolver, problem_from_instance, save
from clipp.scoring import calculate_score
here = Path(__file__).resolve().parent
for name in sys.argv[1:]:
    instance = parse_instance(here / f"{name}.txt")
    solver = HybridSolver(problem_from_instance(instance))
    lines = (here / "solutions" / f"{name}.seq").read_text().split("\n")
    plan = solver.finish([[int(x) for x in l.split()] for l in lines[:instance.num_vehicles]])
    print(name, "score", save(instance, solver.problem, plan, str(here / "solutions" / f"{name}_solution.txt")))
