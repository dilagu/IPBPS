import numpy as np
from math import comb, floor, ceil, factorial
from copy import deepcopy
from mosek.fusion import Expr

def s(d,n):
    return comb(int(n)+int(d),int(n))

def rangeS(d,n):
    return range(s(d,n))

def degree(f, n):
    d = 0

    f = np.trim_zeros(f, trim="b")
    while len(f) > s(d,n):
        d += 1
    return d

def grlex(i, n):
    alpha = np.zeros(n)
    if i == 0:
        return alpha
    
    d = 0
    while i >= s(d,n):
        d += 1
    j = i - s(d-1,n)

    alpha1 = 0
    while j >= s(alpha1,n-1):
        alpha1 += 1
    alpha1 = d - alpha1

    alpha[0] = int(alpha1)
    alpha[1:] = grlex(j,n-1)

    return alpha

def grlexinv(alpha):
    if len(alpha) == 1:
        return int(alpha[0])

    return comb(int(len(alpha) + sum(alpha) - 1), len(alpha)) + grlexinv(alpha[1:])

def exponentFactorial(alpha):
    if len(alpha) == 0:
        return 1
    return factorial(int(alpha[0])) * exponentFactorial(alpha[1:])

def momentMatrixComponent(d, n, gamma):
    return np.matrix([[1 if (grlex(i,n) + grlex(j,n) == gamma).all() else 0 for j in rangeS(d,n)] for i in rangeS(d,n)])

def localizingMatrixComponent(d, n, gamma, f):
    mat = np.zeros((s(d,n), s(d,n)))
    
    for i in rangeS(sum(gamma),n):
        if (grlex(i,n) > gamma).any() or i >= len(f):
            continue

        mat += f[i] * momentMatrixComponent(d, n, gamma - grlex(i,n))

    return mat

def localizingConjugate(d, r, n, f, X):
    return Expr.vstack([Expr.dot(localizingMatrixComponent(d, n, grlex(i,n), f), X) for i in rangeS(2*r,n)])

def u(x, d):
    n = len(x)
    vec = np.zeros(s(d, n))
    for i in rangeS(d, n):
        alpha = grlex(i, n)
        vec[i] = np.prod([x[j]**alpha[j] for j in range(n)])
    return vec

def evalPoly(n, p, x):
    total = 0
    for i in range(len(p)):
        temp = p[i]
        alpha = grlex(i,n)
        for j in range(n):
            if alpha[j] == 0:
                continue
            temp *= x[j]**alpha[j]
        total += temp
    return total

def diffPoly(n, p, i, times=1):
    if times == 0:
        return p
    pp = [0]*len(p)
    for j in range(len(p)):
        alpha = grlex(j,n)
        alpha[i] += 1
        if grlexinv(alpha) >= len(p):
            continue
        pp[j] = p[grlexinv(alpha)] * alpha[i]
    return diffPoly(n, pp, i, times-1)

def diffPolyMon(n, p, alpha):
    temp = p[:]
    for k in range(n):
        temp = diffPoly(n, temp, k, times=alpha[k])
    return temp