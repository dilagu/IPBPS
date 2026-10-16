from bilevel import *
import numpy as np

import sys
import os

import time

def readQBMKPFile(instance, hybrid=True):
    f = open(f"instances/{instance}.prob", "r")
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
    while i < len(data)-1:
        lowerPoly.append([int(float(x)) for x in data[i].split(" ") if x != ""])
        i += 1

    if hybrid:
        problem = SOCProblemData(n1, n2, upperObj, lowerObj)
    else:
        problem = GenericProblemData(n1, n2, upperObj, lowerObj)

    for p in upperPoly:
        problem.addUpperPolyConstraint(p)
    for p in lowerPoly:
        problem.addLowerPolyConstraint(p)
    return problem


queue = [
    [f"manynonconvex3", 0, 1, True],
    [f"manynonconvex3", 0, 1, False],
    [f"manynonconvex4", 0, 1, True],
    [f"manynonconvex4", 0, 1, False],
    [f"manynonconvex5", None, None, True],
    [f"manynonconvex5", None, None, False],
    [f"manynonconvex5", 0, 1, True],
    [f"manynonconvex5", 0, 1, False],
    [f"manynonconvex6", None, None, True],
    [f"manynonconvex6", None, None, False],
    [f"manynonconvex6", 0, 1, True],
    [f"manynonconvex6", 0, 1, False],
    [f"manynonconvex7", None, None, True],
    [f"manynonconvex7", None, None, False],
    [f"manynonconvex7", 0, 1, True],
    [f"manynonconvex7", 0, 1, False],
    [f"manynonconvex8", None, None, True],
    [f"manynonconvex8", None, None, False],
    [f"manynonconvex8", 0, 1, True],
    [f"manynonconvex8", 0, 1, False],
    [f"manynonconvex9", None, None, True],
    [f"manynonconvex9", None, None, False],
    [f"manynonconvex9", 0, 1, True],
    [f"manynonconvex9", 0, 1, False],
]

f = open("runresults3.txt", "w")

for instance, lb, ub, hybrid in queue:
    problem = readQBMKPFile(instance, hybrid)
    
    for i in range(problem.n1):
        if lb is not None:
            problem.addUpperPolyConstraint([-lb] + [1 if i == j else 0 for j in range(problem.n)]) # x - lb >= 0
        if ub is not None:
            problem.addUpperPolyConstraint([ub] + [-1 if i == j else 0 for j in range(problem.n)]) # -x + ub >= 0

    for i in range(problem.n2):
        if lb is not None:
            problem.addLowerPolyConstraint([-lb] + [1 if i+problem.n1 == j else 0 for j in range(problem.n)])
        if ub is not None:
            problem.addLowerPolyConstraint([ub] + [-1 if i+problem.n1 == j else 0 for j in range(problem.n)])
    
    print(f"STARTING INSTANCE {instance}")
    timer = -time.time()
    obj, sol, status = solve(problem, verbosity=7, fixedMessage=True)
    timer += time.time()

    print(f"STATUS IS {status}")
    print(f"OPTIMAL OBJECTIVE VALUE IS {obj}")
    print(f"OPTIMAL SOLUTION IS {sol}")
    print(f"SOLVER TIME IS {timer}s")
    print()

    f.write(f"## RESULTS FOR INSTANCE {instance} ##\n")
    f.write(f"STATUS IS {status}\n")
    f.write(f"OPTIMAL OBJECTIVE VALUE IS {obj}\n")
    f.write(f"OPTIMAL SOLUTION IS {sol}\n")
    f.write(f"SOLVER TIME IS {timer}s\n\n")

    f.flush()

f.close()
