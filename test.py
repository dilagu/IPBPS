"""
Diego Laborda Gutiérrez
Test utility for NLIBP solver.

Can be used by calling "python test.py <file> <verb> <modelReduction>" or "python test.py <file> <verb> <modelReduction> <lb> <ub>"

- file: path to .prob file containing the problem instance.
- verb: integer verbosity level (0 for no logging, 10 for max verbosity)
- modelReduction: do model reduction? (1 for Yes, 0 for No)
- lb: integer lower bound for all variables
- ub: integer upper bound for all variables
"""

from bilevel import *
import numpy as np

import sys
import os

def readProblemFile(instance):
    f = open(instance, "r")
    data = f.read().split("\n")

    n1 = int(data[0].split()[0])
    n2 = int(data[0].split()[1])

    upperObj = [int(x) for x in data[2].split(" ") if x != ""]
    upperPoly = []
    i = 3
    while data[i] != "lower":
        upperPoly.append([int(float(x)) for x in data[i].split(" ") if x != ""])
        i += 1

    lowerObj = [int(x) for x in data[i+1].split(" ") if x != ""]
    lowerPoly = []
    i += 2
    while data[i] != "end":
        lowerPoly.append([int(float(x)) for x in data[i].split(" ") if x != ""])
        i += 1

    problem = SOCProblemData(n1, n2, upperObj, lowerObj)
    for p in upperPoly:
        problem.addUpperPolyConstraint(p)
    for p in lowerPoly:
        problem.addLowerPolyConstraint(p)
    
    return problem

if len(sys.argv)-1 not in [3, 5]:
    print("WRONG USAGE. PROGRAM TAKES 3 or 5 ARGUMENTS.")
    sys.exit(1)

instance = sys.argv[1]
if not os.path.isfile(instance):
    print(f"ERROR. COULDN'T FIND PROBLEM {instance}")
    sys.exit(1)

problem = readProblemFile(instance)

if len(sys.argv) == 6:
    try: 
        lb = float(sys.argv[4])
        ub = float(sys.argv[5])
        for i in range(problem.n1):
            problem.addUpperPolyConstraint([-lb] + [1 if i == j else 0 for j in range(problem.n)]) # x - lb >= 0
            problem.addUpperPolyConstraint([ub] + [-1 if i == j else 0 for j in range(problem.n)]) # -x + ub >= 0

        for i in range(problem.n2):
            problem.addLowerPolyConstraint([-lb] + [1 if i+problem.n1 == j else 0 for j in range(problem.n)])
            problem.addLowerPolyConstraint([ub] + [-1 if i+problem.n1 == j else 0 for j in range(problem.n)])
    except ValueError:
        print("WRONG USAGE. FOURTH AND FIFTH ARGUMENTS MUST BE NUMBERS")
        sys.exit(1)

solData = solve(problem, r=3, verbosity=int(sys.argv[2]), fixedMessage=True, doModelReduction=(sys.argv[3]=="1"))
print(f"STATUS IS {solData["problemStatus"]}")
print(f"OPTIMAL OBJECTIVE VALUE IS {solData["objectiveValue"]}")
print(f"OPTIMAL SOLUTION IS {solData["solution"]}")
print(f"SOLVE TIME IS {solData["time"]}s")
print(f"VISITED {solData["nodes"]} NODES")

cutgenTally = solData["cutgenTally"]
print(f"CUTGEN SUMMARY:")
print(f"> ATTEMPTED TO GENERATE {cutgenTally["total"]} CUTS")
print(f"> FAILED {cutgenTally["failed"]}")
print(f"> {cutgenTally["empty"]} DETECTED EMPTY REGIONS")
print(f"> SUCCEEDED {cutgenTally["success"]} CUTS")
print(f"> {cutgenTally["success1"]} HAD ORDER 1")
print(f"> {cutgenTally["success2"]} HAD ORDER 2")
print(f"> {cutgenTally["success3"]} HAD ORDER 3")
