"""
Diego Laborda Gutiérrez
Moment theory polynomial utilities
"""

import numpy as np
from math import comb, floor, ceil, factorial
from copy import deepcopy
from mosek.fusion import Expr, Matrix
from functools import lru_cache

def s(d,n):
    return comb(int(n)+int(d),int(n))

def rangeS(d,n):
    return range(s(d,n))

def degree(f, n):
    """
    Degree of polynomial.

    Parameters
    ----------
    f : list
        list of polynomial coefficients in grlex
    n : int
        number of variables

    Returns
    -------
    int
        degree of the polynomial
    """
    
    d = 0

    f = np.trim_zeros(f, trim="b")
    while len(f) > s(d,n):
        d += 1
    return d

def grlex(i, n):
    """
    i-th monomial in grlex.

    Parameters
    ----------
    i : int
        index of monomial
    n : int
        number of variables

    Returns
    -------
    numpy.ndarray
        monomial as vector of exponents
    """
    
    alpha = np.zeros(n, dtype=int)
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

"""
Cache monomial basis for efficiency
"""
@lru_cache(maxsize=None)
def grlex_t(i,n):
    return tuple(int(v) for v in grlex(i,n))

@lru_cache(maxsize=None)
def basis(d,n):
    return np.array([grlex_t(i,n) for i in rangeS(d,n)], dtype=int)

@lru_cache(maxsize=None)
def index_table(r, n):
    return {grlex_t(i,n): i for i in rangeS(r,n)}

def grlexinv(alpha):
    """
    Index of monomial in grlex.

    Parameters
    ----------
    alpha : numpy.ndarray
        monomial as vector of exponents

    Returns
    -------
    int
        index of monomial
    """
    
    if len(alpha) == 1:
        return int(alpha[0])

    return comb(int(len(alpha) + sum(alpha) - 1), len(alpha)) + grlexinv(alpha[1:])

def momentMatrixComponent(d, n, gamma):
    """
    Component corresponding to monomial gamma of d-th moment matrix.

    Parameters
    ----------
    d : int
        order of moment matrix
    n : int
        number of variables
    gamma : numpy.ndarray
        monomial corresponding to component

    Returns
    -------
    matrix
        component of d-th moment matrix corresponding to gamma
    """
    
    return np.matrix([[1 if (grlex(i,n) + grlex(j,n) == gamma).all() else 0 for j in rangeS(d,n)] for i in rangeS(d,n)])

def localizingMatrixComponent(d, n, gamma, f):
    """
    Component corresponding to monomial gamma of d-th localizing matrix of polynomial f.


    Parameters
    ----------
    d : int
        order of localizing matrix
    n : int
        number of variables
    gamma : numpy.ndarray
        monomial corresponding to component
    f : list
        list of polynomial coefficients in grlex

    Returns
    -------
    numpy.matrix
        component of d-th localizing matrix corresponding to gamma and f
    """
    
    mat = np.zeros((s(d,n), s(d,n)))
    
    for i in rangeS(sum(gamma),n):
        if (grlex(i,n) > gamma).any() or i >= len(f):
            continue

        mat += f[i] * momentMatrixComponent(d, n, gamma - grlex(i,n))

    return mat

def localizingMap(d, r, n, f):
    """
    Sparse flat form of the localizing matrix's components of polynomial f

    Parameters
    ----------
    d : int
	    order of localizing matrix (usually r - ceil(degree(f)/2))
    r : int
        order of Lasserre relaxation
    n : int
        number of variables
    f : list
        list of polynomial coefficients in grlex

    Returns
    -------
    mosek.Fusion.Matrix
        sparse flat form of the localizing matrix's components
    """

    k = s(d,n)
    N = s(2*r,n)

    B = basis(d,n)
    idx = index_table(2*r,n)

    subi, subj, val = [], [], []
    for i, coef in enumerate(f):
        if coef == 0:
            continue
        gamma = grlex(i,n)
        for a in range(k):
            for b in range(k):
                j = idx.get(tuple(B[a] + B[b] + gamma))
                if j is not None:
                    subi.append(j)
                    subj.append(a*k+b)
                    val.append(float(coef))

    return Matrix.sparse(N, k*k, subi, subj, val)

def localizingConjugate(d, r, n, f, X):
    """
    Conjugate to r-th localizing matrix of polynomial f evaluated at matrix X.

    Parameters
    ----------
    d : int
	    order of localizing matrix (usually r - ceil(degree(f)/2))
    r : int
        order of Lasserre relaxation
    n : int
        number of variables
    f : list
        list of polynomial coefficients in grlex
    X : mosek.fusion.Expression
        matrix at which to evaluate the conjugate

    Returns
    -------
    mosek.fusion.Expression
        conjugate evaluated at X
    """
    
    k = s(d,n)
    return Expr.mul(localizingMap(d, r, n, f), X.reshape(k*k))

def u(x, d):
    """
    Lifting of x variables to moment space.

    Parameters
    ----------
    x : list or ndarray
        variables to lift
    d : int
        order of moment space

    Returns
    -------
    ndarray
        lifted vector of monomials
    """

    n = len(x)
    vec = np.zeros(s(d, n))
    for i in rangeS(d, n):
        alpha = grlex(i, n)
        vec[i] = np.prod([x[j]**alpha[j] for j in range(n)])
    return vec

def evalPoly(n, p, x):
    """
    Polynomial evaluation.

    Parameters
    ----------
    n : int
        number of variables
    p : list
        list of polynomial coefficients in grlex
    x : list
        list of variable values (can be solver variables)

    Returns
    -------
    float or solver expression
        result of evaluation
    """
    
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
    """
    Differentiate polynomial p with respect to variable i.

    Parameters
    ----------
    n : int
        number of variables
    p : list
        list of polynomial coefficients in grlex
    i : int
        index of variable to differentiate with respect to
    times : int, optional
        amount of times to differentiate (1 by default)

    Returns
    -------
    list
        differentiated polynomial 
    """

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
    """
    Differentiate polynomial p with respect to monomial alpha

    Parameters
    ----------
    n : int
        number of variables
    p : list
        list of polynomial coefficients in grlex
    alpha : ndarray
        monomial to differentiate with respect to

    Returns
    -------
    list
        differentiated polynomial 
    """
    
    temp = p[:]
    for k in range(n):
        temp = diffPoly(n, temp, k, times=alpha[k])
    return temp

def quadToPoly(A, b):
    """
    Convert conic quadratic constraint "Ax + b in L" into one or two polynomial constraints.

    Parameters
    ----------
    A : list or numpy.matrix
        matrix of coefficients of quadratic constraint
    b : list or numpy.matrix
        vector of constant terms of quadratic constraint

    Returns
    -------
    list
        list of polynomial constraints equivalent to quadratic constraint
    """
    
    if type(A) is list:
        A = np.matrix(A)
        
    if type(b) is list:
        b = np.matrix([b]).T

    if type(A) is not np.matrix or type(b) is not np.matrix:
        print("error: invalid types")
        return
    
    n = A.shape[1]
    
    Atop = A[0,:]
    Abot = A[1:,:]

    btop = b[0,:][0]
    bbot = b[1:,:]

    poly1 = [btop[0,0]] + list(np.array(Atop).reshape((-1,)))

    bigtop = np.block([[btop, Atop]])
    bigtop = bigtop.T @ bigtop

    bigbot = np.block([[bbot, Abot]])
    bigbot = bigbot.T @ bigbot

    poly2 = [0]*s(2,n)
    for i in rangeS(1,n):
        for j in rangeS(1,n):
            k = grlexinv(grlex(i,n) + grlex(j,n))
            poly2[k] += (bigtop - bigbot)[i,j]

    if (Atop == 0).all():
        return [poly2]
    else:
        return [poly1,poly2]

def fixVarPoly(n, p, fixed):
    """
    Calculate the coefficients of a polynomial after fixing variable values

    Parameters
    ----------
    n : int
        number of variables
    p : list
        list of polynomial coefficients in grlex
    fixed : list
        list of fixed variable values. Must have length n and None values indicate a free variable

    Returns
    -------
    list
        polynomial coefficients in grlex after fixing variables
    """

    temp = [0]*len(p)
    for i, coef in enumerate(p):
        if coef == 0:
            continue

        alpha = grlex(i,n)
        for j, val in enumerate(fixed):
            if val is not None and alpha[j]:
                coef *= val ** alpha[j]
                alpha[j] = 0
        temp[grlexinv(alpha)] += coef
    return temp

def compactPoly(n, p, remove):
    """
    Reduce a polynomial by dropping variables.
    Dropped variables are assumed to be 0. If some variables are fixed to non-zero values, fix before compacting or use fixAndCompactPoly instead.

    Parameters
    ----------
    n : int
        original number of variables
    p : list
        list of polynomial coefficients in grlex
    remove : list
        list of indices of variables to fix

    Returns
    -------
    list
        polynomial coefficients in grlex after dropping variables
    """

    removeList = np.array([i in remove for i in range(n)])
    nn = n-len(remove)
    compacted = [0]*s(degree(p,n),nn)
    for i in range(len(compacted)):
        alpha = grlex(i,nn)
        alphaBig = np.zeros(n)
        alphaBig[~removeList] = alpha
        compacted[i] = p[grlexinv(alphaBig)]
    return compacted 

def fixAndCompactPoly(n, p, fixed):
    """
    Fix a polynomial's variable values and then reduce it by dropping the fixxed variables. Equivalent to using fixedPoly and then compactPoly

    Parameters
    ----------
    n : int
        number of variables
    p : list
        list of polynomial coefficients in grlex
    fixed : list
        list of fixed variable values. Must have length n and None values indicate a free variable

    Returns
    -------
    list
        polynomial coefficients in grlex after fixing and dropping variables
    """

    fixedPoly = fixVarPoly(n, p, fixed)
    remove = [i for i in range(n) if fixed[i] is not None]
    return compactPoly(n,fixedPoly,remove)

def raisePoly(p, prevRemoved):
    """
    Raise a polynomial to a higher variable space. Adds monomials with a zero coefficient corresponding to new variables.

    Parameters
    ----------
    p : list
        list of polynomial coefficients in grlex
    prevRemoved : list
        list of bools. The resulting polynomial will have as many variables as len(prevRemoved). The number of False entries must be the number of variables of p

    Returns
    -------
    list
        raised polynomial coefficients in grlex
    """

    prevRemoved = np.array(prevRemoved)
    if (prevRemoved == False).all():
        return p

    n = len([x for x in prevRemoved if x == False])
    nn = len(prevRemoved)
    raised = [0]*s(degree(p,n),nn)
    for i in range(len(raised)):
        alpha = grlex(i,nn)
        if (alpha[prevRemoved] > 0).any():
            continue
        raised[i] = p[grlexinv(alpha[~prevRemoved])]
    return raised
