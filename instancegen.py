"""
Diego Laborda Gutiérrez
NLIBP instance generation
"""
from poly import *
from bilevel import SOCProblemData
import numpy as np
from math import floor
from itertools import product

def randomQuadraticProblem(n1, n2, m1, m2, rmin, rmax, M, seed=None):
    rng = np.random.default_rng(seed)
    
    n = n1 + n2

    d = rng.integers(low=-M, high=M, endpoint=True, size=n)
    while (d == 0).all():
        d = rng.integers(low=-M, high=M, endpoint=True, size=n)   

    upperObj = [0] + [int(x) for x in d]
    lowerObj = [0] + [-int(x) for x in d]

    problem = SOCProblemData(n1, n2, upperObj, lowerObj)
    
    for i in range(m1):
        a = rng.integers(low=-M, high=M, endpoint=True, size=n)
        while (a == 0).all():
            a = rng.integers(low=-M, high=M, endpoint=True, size=n)

        bound = floor(rmin * np.linalg.norm(a))
        b = rng.integers(low=-bound, high=bound, endpoint=True)
        
        problem.addUpperPolyConstraint([-b] + list(a))

    for j in range(m2):
        radii = rng.uniform(low=rmin, high=rmax, size=n)
        Q,R = np.linalg.qr(rng.normal(size=(n,n)))
        Q *= np.diag(np.sign(np.diag(R)))
        Abar = Q @ np.diag(radii**-2) @ Q.T
        A = np.round(M * Abar)

        poly = [0]*s(2,n)
        poly[0] = M
        for alpha in range(n):
            for beta in range(n):
                ind = grlexinv(grlex(alpha+1, n) + grlex(beta+1, n))
                poly[ind] -= A[alpha,beta]

        problem.addLowerPolyConstraint(poly)

    return problem

def generateProblem(name, n1, n2, m1, m2, rmin, rmax, M):
    args = [name, n1, n2, m1, m2, rmin, rmax, M]
    filename = "-".join([str(_) for _ in args])

    seed = abs(hash(filename))
    
    problem = randomQuadraticProblem(n1, n2, m1, m2, rmin, rmax, M, seed)

    with open(f"instances/{filename}.prob", "w") as f:
        f.write(f"{problem.n1} {problem.n2}\n")
        f.write("upper\n")
        f.write(f"{" ".join([str(round(x)) for x in problem.upperObj])}\n")
        for p in problem.upperPoly:
            f.write(f"{" ".join([str(round(x)) for x in p])}\n")
        f.write("lower\n")
        f.write(f"{" ".join([str(round(x)) for x in problem.lowerObj])}\n")
        for p in problem.lowerPoly:
            f.write(f"{" ".join([str(round(x)) for x in p])}\n")
        f.write("end\n")

        f.write("\n")
        f.write(f"# n1     {n1}\n")
        f.write(f"# n2     {n2}\n")
        f.write(f"# m1     {m1}\n")
        f.write(f"# m1     {m2}\n")
        f.write(f"# rmin   {rmin}\n")
        f.write(f"# rmax   {rmax}\n")
        f.write(f"# M      {M}\n")
        f.write(f"# seed   {seed}")

if __name__ == "__main__":
    nn = [n for n in range(1,10 + 1)] # from 1 to 10 variables each level
    mm = [m for m in range(1,3 + 1)] # from 1 to 3 constraints each level
    RR = [(3.0,5.0), (5.0,10.0), (10.0,15.0)]
    MM = [100,200,500]

    N = 10

    for args in product(nn, mm, RR, MM):
        n1 = args[0]
        n2 = args[0]
        m1 = args[1]
        m2 = args[1]
        rmin = args[2][0]
        rmax = args[2][1]
        M = args[3]
        
        for i in range(N):
            name = f"instance-{i+1}"
            generateProblem(name, n1, n2, m1, m2, rmin, rmax, M)
