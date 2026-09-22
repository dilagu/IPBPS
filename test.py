from bilevel import *
import numpy as np

import sys
import os

def readQBMKPFile(instance):
    f = open(f"instances/{instance}.prob", "r")
    data = f.read().split("\n")

    n1 = int(data[0].split()[0])
    n2 = int(data[0].split()[1])

    upperObj = [int(x) for x in data[2].split(" ")]
    upperPoly = []
    i = 3
    while data[i] != "lower":
        upperPoly.append([int(float(x)) for x in data[i].split(" ")])
        i += 1

    lowerObj = [int(x) for x in data[i+1].split(" ")]
    lowerPoly = []
    i += 2
    while i < len(data)-1:
        lowerPoly.append([int(float(x)) for x in data[i].split(" ")])
        i += 1

    problem = ProblemData(n1, n2, upperObj, lowerObj)
    for p in upperPoly:
        problem.addUpperPolyConstraint(p)
    for p in lowerPoly:
        problem.addLowerPolyConstraint(p)
    return problem

if len(sys.argv) != 2:
	print("WRONG USAGE. PROGRAM TAKES 1 ARGUMENT.")

instance = sys.argv[1]
if not os.path.isfile(f"instances/{instance}.prob"):
	print(f"ERROR. COULDN'T FIND PROBLEM {instance}")

problem = readQBMKPFile(instance)

for i in range(problem.n1):
    problem.addUpperPolyConstraint([0] + [1 if i == j else 0 for j in range(problem.n)])
    problem.addUpperPolyConstraint([3] + [-1 if i == j else 0 for j in range(problem.n)])

for i in range(problem.n2):
    problem.addLowerPolyConstraint([0] + [1 if i+problem.n1 == j else 0 for j in range(problem.n)])
    problem.addLowerPolyConstraint([3] + [-1 if i+problem.n1 == j else 0 for j in range(problem.n)])  

obj, sol, status = solve(problem, verbosity=5)
print(f"OPTIMAL OBJECTIVE VALUE IS {obj}")
print(f"OPTIMAL SOLUTION IS {sol}")
