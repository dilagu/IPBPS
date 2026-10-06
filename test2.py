from bilevel import *
import numpy as np

import sys
import os

import time

def readQBMKPFile(instance):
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

    problem = GenericProblemData(n1, n2, upperObj, lowerObj)
    for p in upperPoly:
        problem.addUpperPolyConstraint(p)
    for p in lowerPoly:
        problem.addLowerPolyConstraint(p)
    return problem


queue = [
    ["PET2", 0, 2],
    ["PET2", 0, 3],
    ["PET3", 0, 1],
    ["PET3", 0, 2]
]

f = open("runresults.txt", "w")

for instance, lb, ub in queue:
    problem = readQBMKPFile(instance)
    
    for i in range(problem.n1):
        problem.addUpperPolyConstraint([-lb] + [1 if i == j else 0 for j in range(problem.n)]) # x - lb >= 0
        problem.addUpperPolyConstraint([ub] + [-1 if i == j else 0 for j in range(problem.n)]) # -x + ub >= 0

    for i in range(problem.n2):
        problem.addLowerPolyConstraint([-lb] + [1 if i+problem.n1 == j else 0 for j in range(problem.n)])
        problem.addLowerPolyConstraint([ub] + [-1 if i+problem.n1 == j else 0 for j in range(problem.n)])
    
    print(f"STARTING INSTANCE {instance}")
    timer = -time.time()
    obj, sol, status = solve(problem, verbosity=7)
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

f.close()    
    
