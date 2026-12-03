"""
Diego Laborda Gutiérrez
Collect all solution information into a .csv file
"""

import csv
from itertools import product

import sys

nn = [n for n in range(2,10+1,2)]
nn = [n for n in range(1,10+1)]
mm = [m for m in range(1,3 + 1)]
RR = [(3.0,5.0), (5.0,10.0), (10.0,15.0)]
MM = [100]

NN = [N for N in range(1,10+1)]

instancecolumns = ["instance name", "n1", "n2", "m1", "m2", "rmin", "rmax", "M"]
solutioncolumns = ["status", "objective", "solution", "time", "nodes", "cuts", "failed_cuts", "empty_cuts", "order_1_cuts", "order_2_cuts"]

csvname = sys.argv[1] if len(sys.argv) > 1 else "results.csv"

with open(csvname, "w", newline="") as csvf:
    
    writer = csv.writer(csvf)
    writer.writerow(instancecolumns + solutioncolumns)    

    for args in product(nn, mm, RR, NN, MM):
        n1 = args[0]
        n2 = args[0]
        m1 = args[1]
        m2 = args[1]
        rmin = args[2][0]
        rmax = args[2][1]
        N = args[3]
        M = args[4]

        name = f"instance-{N}-{n1}-{n2}-{m1}-{m2}-{rmin}-{rmax}-{M}"

        try: 
            with open(f"results/{name}.sol", "r") as f:
                lines = f.read().split("\n")[:-1]
                data = dict([line.split(maxsplit=1) for line in lines])  
                writer.writerow([name, n1, n2, m1, m2, rmin, rmax, M] + [data[key] for key in solutioncolumns])
        except Exception as e:
            pass
