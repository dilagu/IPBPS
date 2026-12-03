"""
Diego Laborda Gutiérrez
Parallel execution of all instances
"""

import numpy as np
import sys
import os
import csv
import time
from itertools import product
from multiprocessing import Pool

for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"

from bilevel import *

def readProblemFile(instance):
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
    while data[i] != "end":
        lowerPoly.append([int(float(x)) for x in data[i].split(" ") if x != ""])
        i += 1

    problem = SOCProblemData(n1, n2, upperObj, lowerObj)
    for p in upperPoly:
        problem.addUpperPolyConstraint(p)
    for p in lowerPoly:
        problem.addLowerPolyConstraint(p)
    
    return problem

def solveProblem(instance):
    with open(f"results_/{instance}.sol", "w") as f, open(f"results_/{instance}.log", "w") as logf:
            problem = readProblemFile(instance)
            print(f"> STARTED INSTANCE {instance}")
            solData = solve(problem, r=2, verbosity=7, fixedMessage=False, logFile=logf, doModelReduction=True, timeLimit=7200)
            print(f"< SOLVED INSTANCE {instance}")
            
            f.write(f"name {instance}\n")
            f.write(f"status {solData["problemStatus"]}\n")
            f.write(f"objective {solData["objectiveValue"]}\n")
            f.write(f"solution {solData["solution"]}\n")
            f.write(f"time {solData["time"]}\n")
            f.write(f"nodes {solData["nodes"]}\n")

            cutgenTally = solData["cutgenTally"]
            f.write(f"cuts {cutgenTally["total"]}\n")
            f.write(f"failed_cuts {cutgenTally["failed"]}\n")
            f.write(f"empty_cuts {cutgenTally["empty"]}\n")
            f.write(f"order_1_cuts {cutgenTally["success1"]}\n")
            f.write(f"order_2_cuts {cutgenTally["success2"]}\n")

if __name__ == "__main__":
    nn = [n for n in range(2,10+1,2)]
    mm = [m for m in range(1,3 + 1)] # from 1 to 3 constraints each level
    RR = [(3.0,5.0), (5.0,10.0), (10.0,15.0)]
    
    N = 5
    
    queue = []
    
    for args in product(nn, mm, RR):
        n1 = args[0]
        n2 = args[0]
        m1 = args[1]
        m2 = args[1]
        rmin = args[2][0]
        rmax = args[2][1]
        
        for i in range(N):
            queue.append(f"instance-{i+1}-{n1}-{n2}-{m1}-{m2}-{rmin}-{rmax}-100")
    
    with Pool(processes=3, maxtasksperchild=1) as pool:
        for _ in pool.imap_unordered(solveProblem, queue, chunksize=1):
            pass
