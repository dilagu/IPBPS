"""
Diego Laborda Gutiérrez
Non-linear Integer Bilevel Programming Solver
"""

from poly import *
import cplex
from cplex.callbacks import SolutionSource
import numpy as np
import mosek
import mosek.fusion as mk
import mosek.fusion.pythonic
from mosek.fusion import ProblemStatus, SolutionStatus
import time
import threading
import sys

class VerboseLogger:
    """
    Class to control the logging according to a verbosity parameter and to display a fixed progress message.

    It is recommended to use a fixed message only when printing to a terminal and not to use it when printing to a file.
    """
    
    def __init__(self, verbosity, fixed, doFixed=False, logFile=None):
        self.verbosity = verbosity
        self.doFixed = doFixed
        self.logFile=logFile
        self.setFixed(fixed)

    def __call__(self, verb, *args):
        if self.verbosity >= verb:
            if self.doFixed:
                charlength = sum([len(str(arg)) for arg in args]) - len(args) + 1
                pad = len(self.fixed) - charlength + 1
                if pad > 0:
                    print(*args, " "*pad, file=self.logFile)
                else:
                    print(*args)
                print(self.fixed, end="\r", flush=True, file=self.logFile)
            else:
                print(*args, file=self.logFile)

    def setFixed(self, fixed):
        self.fixed = fixed
        if self.doFixed:
            print(fixed, end="\r", flush=True, file=self.logFile)
            

def cplexAddPolyConstraints(model, problem):
    """
    Add all linear and quadratic constraints from problem to cplex model.

    Parameters
    ----------
    model : cplex.Cplex
        cplex model
    problem : GenericProblemData or SOCProblemData
        problem data
    """
    
    for p in problem.upperPoly + problem.lowerPoly:
        cplexAddPolyConstraint(model, problem.n, p)

def cplexAddPolyConstraint(model, n, p):
    """
    Add linear or quadratic polynomial constraint to cplex model.

    Parameters
    ----------
    model : cplex.Cplex
        cplex model
    n : int
        number of variables
    p : list
        list of polynomial coefficients in grlex
    """
    
    p = [float(x) for x in p]
    
    lin = [[i,p[1+i]] for i in range(n) if p[1+i] != 0 ]
    lin = [list(row) for row in zip(*lin)]

    if degree(p,n) > 1:
        quad = []
        for i in range(int(n*(n+1)/2)):
            coef = p[1+n+i]
            if coef == 0:
                continue
            
            exp = grlex(1+n+i,n)
            var1 = 0
            for j in range(n):
                if exp[j] > 0:
                    var1 = j
                    break
            exp[var1] -= 1
    
            var2 = 0
            for j in range(n):
                if exp[j] > 0:
                    var2 = j
                    break
            quad.append([var1, var2, coef])
        quad = [list(row) for row in zip(*quad)]

        if len(lin) > 0:
            model.quadratic_constraints.add(rhs=-p[0], lin_expr=lin, quad_expr=quad, sense="G")
        else:
            model.quadratic_constraints.add(rhs=-p[0], quad_expr=quad, sense="G")
    else:
        model.linear_constraints.add(rhs=[-p[0]], lin_expr=[lin], senses="G")

def mosekConeProductVar(model, cones, name):
    """
    Creates a mosek variable in a product of cones.

    Parameters
    ----------
    model : mosek.fusion.Model
        model to add the variable to
    cones : list
        list of cones (mosek.fusion.LinearDomain or mosek.fusion.ConeDomain)
    name : str
        variable name (i-th individual variable will be named name-i)

    Returns
    -------
    mosek.fusion.Expression
        vertical stack of all individual variables
    list
        list of all individual variables
    """

    variables = [model.variable(f"{name}-{i}", cone) for i,cone in enumerate(cones)]
    var = mk.Var.vstack(variables)
    return var, variables

def mosekQuadOrLinearDomain(dim):
    return mk.Domain.greaterThan(0) if dim == 1 else mk.Domain.inQCone(dim)

def solveLower(x, problem):
    """
    Solve lower problem at a fixed x solution.

    Parameters
    ----------
    x : list
        list of fixed x upper variables.
    problem : GenericProblemData or SOCProblemData
        problem data

    Returns
    -------
    float
        lower problem optimal objective value
    list
        lower problem optimal solution
    """
    
    with cplex.Cplex() as lower:
        lower.parameters.threads.set(1)
        lower.objective.set_sense(lower.objective.sense.minimize)
        varnames = [f"x{i}" for i in range(problem.n1)] + [f"y{i}" for i in range(problem.n2)]
        lower.variables.add(obj=[0]*problem.n, types=["I"]*problem.n, names=varnames, lb=[-cplex.infinity]*problem.n)
        lower.linear_constraints.add(lin_expr=[[[i],[1]] for i in range(problem.n1)], rhs=[round(xx) for xx in x], senses=["E"]*problem.n1)

        lower.variables.add(obj=[1], types=["C"], names=["t"], lb=[-cplex.infinity])
        
        lin = [[i,-problem.lowerObj[1+i]] for i in range(problem.n) if problem.lowerObj[1+i] != 0] + [["t",1]]
        lin = [list(row) for row in zip(*lin)]

        if degree(problem.lowerObj,problem.n) > 1:
            quad = []
            for i in range(int(problem.n*(problem.n+1)/2)):
                coef = -problem.lowerObj[1+problem.n+i]
                if coef == 0:
                    continue
                
                exp = grlex(1+problem.n+i,problem.n)
                var1 = 0
                for j in range(problem.n):
                    if exp[j] > 0:
                        var1 = j
                        break
                exp[var1] -= 1
        
                var2 = 0
                for j in range(problem.n):
                    if exp[j] > 0:
                        var2 = j
                        break
                quad.append([var1, var2, coef])
            quad = [list(row) for row in zip(*quad)]

            if len(lin) > 0:
                lower.quadratic_constraints.add(rhs=problem.lowerObj[0], lin_expr=lin, quad_expr=quad, sense="G")
            else:
                lower.quadratic_constraints.add(rhs=problem.lowerObj[0], quad_expr=quad, sense="G")
        else:
            lower.linear_constraints.add(rhs=[problem.lowerObj[0]], lin_expr=[lin], senses="G")

        
        for p in problem.lowerPoly:
            cplexAddPolyConstraint(lower, problem.n, p)

        lower.set_results_stream(None)
        lower.solve()

        if lower.solution.get_status() in [101, 102]: # OPTIMAL
            return lower.solution.get_objective_value(), lower.solution.get_values()[problem.n1:problem.n], lower.solution.get_status()
        else:
            return None, None, lower.solution.get_status()

    
class GenericProblemData:
    """
    Class to contain all problem data for generic polynomial problems.
    """

    def __init__(self, n1, n2, upperObj, lowerObj):
        self.n1 = n1
        self.n2 = n2
        self.n = n1 + n2

        self.upperPoly = []
        self.lowerPoly = []
        
        self.upperObj = upperObj[:]
        self.lowerObj = lowerObj[:]

    def addUpperPolyConstraint(self, cons):
        self.upperPoly.append(cons)

    def addLowerPolyConstraint(self, cons):
        self.lowerPoly.append(cons)
    

class SOCProblemData:
    """
    Class to contain all problem data for Second-Order Cone problems.
    """

    def __init__(self, n1, n2, upperObj, lowerObj):
        self.n1 = n1
        self.n2 = n2
        self.n = n1 + n2

        self.upperLinearConstraints = []
        self.lowerLinearConstraints = []

        self.upperQuadConstraints = []
        self.lowerQuadConstraints = []
        
        self.upperPoly = []
        self.lowerPoly = []
        
        self.upperObj = upperObj[:]
        self.lowerObj = lowerObj[:]

    def addUpperPolyConstraint(self, cons):
        if degree(cons, self.n) <= 1:
            self.upperLinearConstraints.append(cons)
            self.upperPoly.append(cons)
            return
        if degree(cons, self.n) > 2:
            print("ERROR: POLYNOMIAL DEGREE CAN'T BE HIGHER THAN 2")
            return

        A = np.matrix(np.zeros((self.n, self.n)))
        A[np.triu_indices(self.n)] = cons[1+self.n:]
        A = -0.5*(A + A.T)

        eigvals, eigvec = np.linalg.eigh(A)
        if np.any(eigvals < 0):
            print("ERROR: INVALID NON-CONCAVE POLYNOMIAL")
            return
        
        B = np.trim_zeros(np.diag(eigvals**0.5) @ eigvec.T, axis=0)
        b = np.matrix([cons[1:1+self.n]])

        self.upperQuadConstraints.append({
            "A": np.block([[0.5*b],[-0.5*b],[B]]),
            "b": np.block([[0.5*(1+cons[0])], [0.5*(1-cons[0])]] + [[0]]*B.shape[0])
        })
        self.upperPoly.append(cons)
        
        
    def addLowerPolyConstraint(self, cons):
        if degree(cons, self.n) <= 1:
            self.lowerLinearConstraints.append(cons)
            self.lowerPoly.append(cons)
            return
        if degree(cons, self.n) > 2:
            print("ERROR: POLYNOMIAL DEGREE CAN'T BE HIGHER THAN 2")
            return

        A = np.matrix(np.zeros((self.n, self.n)))
        A[np.triu_indices(self.n)] = cons[1+self.n:]
        A = -0.5*(A + A.T)

        eigvals, eigvec = np.linalg.eigh(A)
        if np.any(eigvals < 0):
            print("ERROR: INVALID NON-CONCAVE POLYNOMIAL")
            return
        
        B = np.trim_zeros(np.diag(eigvals**0.5) @ eigvec.T, axis=0)
        b = np.matrix([cons[1:1+self.n]])

        self.lowerQuadConstraints.append({
            "A": np.block([[0.5*b],[-0.5*b],[B]]),
            "b": np.block([[0.5*(1+cons[0])], [0.5*(1-cons[0])]] + [[0]]*B.shape[0])
        })
        self.lowerPoly.append(cons)
    
    def addUpperQuadConstraint(self, A, b):
        if type(A) is list:
            A = np.matrix(A)
        
        if type(b) is list:
            b = np.matrix([b]).T
        
        self.upperQuadConstraints.append({"A": A, "b": b})
        self.upperPoly += quadToPoly(A,b)
    
    def addLowerQuadConstraint(self, A, b):
        if type(A) is list:
            A = np.matrix(A)
        
        if type(b) is list:
            b = np.matrix([b]).T
            
        self.lowerQuadConstraints.append({"A": A, "b": b})
        self.lowerPoly += quadToPoly(A,b)

    def coneDimension(self):
        dim = len(self.upperLinearConstraints) + len(self.lowerLinearConstraints)
        for cons in self.upperQuadConstraints + self.lowerQuadConstraints:
            dim += cons["A"].shape[0]
        return dim
    
    def getBigMatrix(self, block=False):
        A = np.matrix(np.zeros((self.coneDimension(), self.n)))
        b = np.matrix(np.zeros((self.coneDimension(), 1)))
        for i,p in enumerate(self.upperLinearConstraints + self.lowerLinearConstraints):
            A[i,:] = p[1:]
            b[i,0] = p[0]

        i = len(self.upperLinearConstraints + self.lowerLinearConstraints)
        for cons in self.upperQuadConstraints + self.lowerQuadConstraints:
            dim = cons["A"].shape[0]
            A[i:i+dim,:] = cons["A"]
            b[i:i+dim,0] = cons["b"]
            i += dim
            
        return np.block([b,A]) if block else (A,b)

    def getConeProduct(self):
        nLinear = len(self.upperLinearConstraints + self.lowerLinearConstraints)
        orthant = [mk.Domain.greaterThan(0,nLinear)] if nLinear > 0 else []
        return orthant + [mk.Domain.inQCone(cons["A"].shape[0]) for cons in self.upperQuadConstraints + self.lowerQuadConstraints]

    def getLowerObjConic(self, ub, block=False):
        deg = degree(self.lowerObj, self.n)
        if deg == 1:
            A = -np.matrix([self.lowerObj[1:]])
            b = np.matrix([[ub-self.lowerObj[0]]])
            return np.block([b,A]) if block else (A,b)
        
        A = np.matrix(np.zeros((self.n+2, self.n)))
        C = np.matrix(np.zeros((self.n, self.n)))
        C[np.triu_indices(self.n)] = self.lowerObj[1+self.n:]
        C = 0.5 * (C + C.T)

        eigvals, eigvec = np.linalg.eigh(C)
        B = np.trim_zeros(np.diag(eigvals**0.5) @ eigvec.T, axis=0)
        d = np.matrix([self.lowerObj[1:1+self.n]])
        c = self.lowerObj[0]

        A = np.block([[-0.5*d], [0.5*d], [B]])
        b = np.matrix([[0.5*(1+ub-c)], [0.5*(1-ub+c)]] + [[0]]*B.shape[0])
        
        return np.block([b,A]) if block else (A,b)

def fixAndCompactProblem(problem, fixed):
    """
    Reduces a problem's objective functions and constraints when a variable's value is fixed.

    Parameters
    ----------
    problem : GenericProblemData or SOCProblemData
        the problem to reduce
    fixed : list
        the list of fixed variable values. Must have length problem.n and has None at unfixed variables' corresponding indices
    """

    n1 = problem.n1 - len([x for x in fixed[:problem.n1] if x is not None])
    n2 = problem.n2 - len([x for x in fixed[problem.n1:] if x is not None])
    n = n1 + n2

    upperObj = fixAndCompactPoly(problem.n, problem.upperObj, fixed)
    lowerObj = fixAndCompactPoly(problem.n, problem.lowerObj, fixed)

    if type(problem) is GenericProblemData:
        compacted = GenericProblemData(n1, n2, upperObj, lowerObj)
        for p in problem.upperPoly:
            pp = fixAndCompactPoly(problem.n, p, fixed)
            if len(pp) > 1:
                compacted.addUpperPolyConstraint(pp)
        for p in problem.lowerPoly:
            pp = fixAndCompactPoly(problem.n, p, fixed)
            if len(pp) > 1:
                compacted.addLowerPolyConstraint(pp)
        
        return compacted
    elif type(problem) is SOCProblemData:
        compacted = SOCProblemData(n1, n2, upperObj, lowerObj)

        for p in problem.upperPoly:
            pp = fixAndCompactPoly(problem.n, p, fixed)
            if degree(pp,n) == 1:
                compacted.addUpperPolyConstraint(pp)
        for p in problem.lowerPoly:
            pp = fixAndCompactPoly(problem.n, p, fixed)
            if degree(pp,n) == 1:
                compacted.addLowerPolyConstraint(pp)

        for p in problem.upperQuadConstraints:
            fixedList = np.array([x is not None for x in fixed])
            fixedVals = np.array([x for x in fixed if x is not None])
            A = p["A"][:,~fixedList]
            
            b = p["b"] + (p["A"][:,fixedList]@fixedVals).T
            compacted.addUpperQuadConstraint(A, b)

        for p in problem.lowerQuadConstraints:
            fixedList = np.array([x is not None for x in fixed])
            fixedVals = np.array([x for x in fixed if x is not None])
            A = p["A"][:,~fixedList]
            
            b = p["b"] + (p["A"][:,fixedList]@fixedVals).T
            compacted.addLowerQuadConstraint(A, b)
        
        return compacted

def cutgen(r, xstar, problem, yhat, lowerObjHat, lowerPolyHat, eps=0.5, verbosity=0, logFile=None, timeLimit=None):
    """
    Generate disjunctive cut to separate xstar from bilevel feasible region.

    Parameters
    ----------
    r : int
        order of Putinar relaxation
    xstar : list
        list of variable values to separate
    problem : GenericProblemData or SOCProblemData
        problem data
    yhat : list
        list of variable values of improving lower problem solution
    lowerObjHat : list
        objective polynomial that defines the bilevel-free set along with the polynomials in lowerPolyHat
    lowerPolyHat : list
        list of constraint polynomials defining the bilevel-free set along with lowerObjHat
    eps : float, optional
        amount to inflate bilevel-free set (0.5 by default, should in (0,1))
    verbosity : int
        verbosity level for logging
    logFile : TextIOBase
        file object for logging. If None, logs to sys.stdout
    timeLimit : float
        time limit for the cut generation problem in seconds. Cut generation is interrumpted when it takes more than time limit seconds. Ignored if None

    Returns
    -------
    float
        cut generation program optimal objective value, ie., cut depth (None if program fails)
    list
        list of coefficients of cut in grlex (None if program fails)
    mosek.fusion.SolutionStatus
        cut generation program solution status
    mosek.fusion.ProblemStatus
        cut generation program problem status
    """

    if type(problem) is GenericProblemData:
        return cutgen_generic(r, xstar, problem, yhat, lowerObjHat, lowerPolyHat, eps, verbosity, logFile, timeLimit)
    elif type(problem) is SOCProblemData:
        return cutgen_soc(r, xstar, problem, yhat, lowerObjHat, lowerPolyHat, eps, verbosity, logFile, timeLimit)

def cutgen_generic(r, xstar, problem, yhat, lowerObjHat, lowerPolyHat, eps=0.5, verbosity=0, logFile=None, timeLimit=None):
    allPoly = problem.upperPoly + problem.lowerPoly

    rAll = [ceil(degree(p, problem.n)/2) for p in allPoly]

    #lowerObjOpt = evalPoly(problem.n, problem.lowerObj, xstar[:problem.n1] + yhat)

    m1 = len(problem.upperPoly)
    m2 = len(problem.lowerPoly)
    m = m1 + m2

    polyHat = [list(p) for p in lowerPolyHat if degree(p, problem.n) >= 1]
    polyN = len(polyHat)
    for j in range(polyN):
        polyHat[j][0] += eps

    rG = ceil(degree(lowerObjHat, problem.n)/2)
    rLower = [ceil(degree(p, problem.n)/2) for p in polyHat]
    
    with mk.Model() as M:
        if r >= 2 and verbosity >= 7:
    	    M.setLogHandler(sys.stdout if logFile is None else logFile)
    	    M.setSolverParam("log", 10)

        M.setSolverParam("numThreads", 1)

        alpha = M.variable(1+problem.n, mk.Domain.unbounded())
        alphaLong = mk.Expr.vstack(alpha, mk.Expr.zeros(s(2*r, problem.n) - 1 - problem.n))

        LambdaG = M.variable("LambdaG", mk.Domain.inPSDCone(s(r, problem.n)))
        Lambda = [M.variable(f"Lambda{j}", mk.Domain.inPSDCone(s(r, problem.n))) for j in range(polyN)]
    
        GammaG = M.variable("GammaG", mk.Domain.inPSDCone(s(r-rG, problem.n)))
        Gamma = [M.variable(f"Gamma{j}", mk.Domain.inPSDCone(s(r-rLower[j], problem.n))) for j in range(polyN)]
    
        DeltaG = [M.variable(f"DeltaG-{i}", mk.Domain.inPSDCone(s(r-rAll[i], problem.n))) for i in range(m)]
        Delta = [[ M.variable(f"Delta{j}-{i}", mk.Domain.inPSDCone(s(r-rAll[i], problem.n))) for i in range(m)] for j in range(polyN)]

        M.objective(mk.ObjectiveSense.Minimize, mk.Expr.dot(alpha[1:], xstar) + alpha[0])

        if degree(lowerObjHat, problem.n) >= 1:
            M.constraint(alphaLong == localizingConjugate(r,r,problem.n,[1],LambdaG) + \
                localizingConjugate(r-rG,r,problem.n,lowerObjHat,GammaG) + \
                Expr.add([localizingConjugate(r-rAll[i],r,problem.n,allPoly[i],DeltaG[i]) for i in range(m)])
            )
        for j in range(polyN):
            M.constraint(alphaLong == localizingConjugate(r,r,problem.n,[1],Lambda[j]) - \
                localizingConjugate(r-rLower[j],r,problem.n,polyHat[j],Gamma[j]) + \
                Expr.add([localizingConjugate(r-rAll[i],r,problem.n,allPoly[i],Delta[j][i]) for i in range(m)])
            )

        M.constraint(mk.Expr.vstack(1,alpha[1:]), mk.Domain.inQCone())
        
        if timeLimit is not None:
            startTime = time.time()
            def timeCallback(caller):
                if time.time() - startTime >= timeLimit:
                    return 1
                return 0
            M.setCallbackHandler(timeCallback)
    
        M.solve()

        if M.getPrimalSolutionStatus() != mk.SolutionStatus.Optimal:
           return None, None, M.getPrimalSolutionStatus(), M.getProblemStatus()

        return M.primalObjValue(), alpha.level(), M.getPrimalSolutionStatus(), M.getProblemStatus()


def cutgen_soc(r, xstar, problem, yhat, lowerObjHat, lowerPolyHat, eps=0.5, verbosity=0, logFile=None, timeLimit=None):
    allPoly = problem.upperPoly + problem.lowerPoly

    rAll = [ceil(degree(p, problem.n)/2) for p in allPoly]

    #lowerObjOpt = evalPoly(problem.n, problem.lowerObj, xstar[:problem.n1] + yhat)
    #lowerObjCon = problem.getLowerObjConic(lowerObjOpt, block=True)

    bigMat = problem.getBigMatrix(block=True)

    m1 = len(problem.upperPoly)
    m2 = len(problem.lowerPoly)
    m = m1 + m2


    linearPolyHat = []
    quadPolyHat = []
    for j in range(m2):
        temp = list(lowerPolyHat[j])
        temp[0] += eps

        deg = degree(temp, problem.n)
        if deg == 1:
            linearPolyHat.append(temp[:1+problem.n])
        elif deg > 1:
            quadPolyHat.append(temp)
    linearPolyN = len(linearPolyHat)
    quadPolyN = len(quadPolyHat)

    rLower = [ceil(degree(p, problem.n)/2) for p in quadPolyHat]
    
    with mk.Model() as M:
        if r >= 2 and verbosity >= 7:
            M.setLogHandler(sys.stdout if logFile is None else logFile)
            M.setSolverParam("log", 10)

        M.setSolverParam("numThreads", 1)

        alpha = M.variable(1+problem.n, mk.Domain.unbounded())
        alphaLong = mk.Expr.vstack(alpha, mk.Expr.zeros(s(2*r, problem.n) - 1 - problem.n))

        lambdaG = M.variable("lambdaG", mk.Domain.greaterThan(0))
        #gammaG = M.variable("gammaG", mosekQuadOrLinearDomain(lowerObjCon.shape[0]))
        gammaG = M.variable("gammaG", mk.Domain.greaterThan(0))
        deltaG, deltaG_ = mosekConeProductVar(M, problem.getConeProduct(), "deltaG")

        lambdaa = None
        Lambda = None

        gamma = None
        Gamma = None

        delta, delta_ = None, None
        Delta = None
    
        if linearPolyN > 0:
            lambdaa = [M.variable(f"lambda{j}", mk.Domain.greaterThan(0)) for j in range(linearPolyN)]
            gamma = [M.variable(f"gamma{j}", mk.Domain.greaterThan(0)) for j in range(linearPolyN)]
            delta, delta_ = [list(row) for row in zip(*[
                mosekConeProductVar(M, problem.getConeProduct(), f"delta{j}") for j in range(linearPolyN)
            ])]
    
        if quadPolyN > 0:
            Lambda = [M.variable(f"Lambda{j}", mk.Domain.inPSDCone(s(r, problem.n))) for j in range(quadPolyN)]
            Gamma = [M.variable(f"Gamma{j}", mk.Domain.inPSDCone(s(r-rLower[j], problem.n))) for j in range(quadPolyN)]
            Delta = [[ M.variable(f"Delta{j}-{i}", mk.Domain.inPSDCone(s(r-rAll[i], problem.n))) for i in range(m)] for j in range(quadPolyN)]
    
        M.objective(mk.ObjectiveSense.Minimize, mk.Expr.dot(alpha[1:], xstar) + alpha[0])
    
        one = np.zeros(1+problem.n)
        one[0] = 1
        #M.constraint(alpha == one * lambdaG + bigMat.T @ deltaG + problem.getLowerObjConic(lowerObjOpt + eps, block=True).T @ gammaG)
        if degree(lowerObjHat, problem.n) >= 1:
            M.constraint(alpha == one * lambdaG + bigMat.T @ deltaG + np.array(lowerObjHat) * gammaG)
        
        for j in range(quadPolyN):
            M.constraint(alphaLong == localizingConjugate(r,r,problem.n,[1],Lambda[j]) - \
                localizingConjugate(r-rLower[j],r,problem.n,quadPolyHat[j],Gamma[j]) + \
                Expr.add([localizingConjugate(r-rAll[i],r,problem.n,allPoly[i],Delta[j][i]) for i in range(m)])
            )
    
        for j in range(linearPolyN):
            M.constraint(alpha == one * lambdaa[j] + bigMat.T @ delta[j] - linearPolyHat[j] * gamma[j])
        
        M.constraint(mk.Expr.vstack(1,alpha[1:]), mk.Domain.inQCone())
        
        if timeLimit is not None:
            startTime = time.time()
            def timeCallback(caller):
                if time.time() - startTime >= timeLimit:
                    return 1
                return 0
            M.setCallbackHandler(timeCallback)

        M.solve()

        if M.getPrimalSolutionStatus() != mk.SolutionStatus.Optimal:
            return None, None, M.getPrimalSolutionStatus(), M.getProblemStatus()
    
        return M.primalObjValue(), alpha.level(), M.getPrimalSolutionStatus(), M.getProblemStatus()

class InfoBranchCallback(cplex.callbacks.BranchCallback):
    """
    Branch Callback to attach the previously generated cuts and branching information to each node of the B&B tree.
    """
    
    def __call__(self):
        current_node_id = self.get_node_ID()
        
        parent_data = self.get_node_data() or {"cuts": [], "branching": []}
        
        for i in range(self.get_num_branches()):
            objective_estimate, variables = self.get_branch(i)

            self.log(10, f"BRANCHED NODE {current_node_id} WITH {variables}")
            self.log(10)
            
            child_node_data = {
                "cuts": parent_data["cuts"],
                "branching": parent_data["branching"] + variables
            }
            
            self.make_branch(
                objective_estimate, variables=variables,
                node_data=child_node_data
            )

class CutGenCallback(cplex.callbacks.LazyConstraintCallback):
    """
    Constraint Callback to generate locally valid cuts at each bilevel-infeasible node.
    """

    artificialIncumbentObj = None
    artificialIncumbentSol = None
    
    def __call__(self):
        if self.get_solution_source() != SolutionSource.node_solution:
            return

        sol = [round(x) for x in self.get_values(self.varnames)]

        branchingPoly = []
        branching = []
        if self.get_node_data():
            branching = self.get_node_data()["branching"]

        lb = {}
        ub = {}
        for b in branching:
            var, sense, val = b
            if sense == "L":
                if var in lb.keys():
                    lb[var] = max(lb[var], val)
                else:
                    lb[var] = val
            elif sense == "U":
                if var in ub.keys():
                    ub[var] = min(ub[var], val)
                else:
                    ub[var] = val

        fixed = [None]*self.problem.n
        hasFixed = False
        for i in range(self.problem.n):
            if self.doModelReduction and i in lb.keys() and i in ub.keys() and lb[i] == ub[i]:
                fixed[i] = lb[i]
                hasFixed = True
                continue
            if i in lb.keys():
                branchingPoly.append([-lb[i]] + [1 if j==i else 0 for j in range(self.problem.n)])
            if i in ub.keys():
                branchingPoly.append([ub[i]] + [-1 if j==i else 0 for j in range(self.problem.n)])
            
        if self.doModelReduction and hasFixed:
            self.log(7, f"NODE HAS {len([x for x in fixed if x is not None])} FIXED VARIABLES")        

        lowerObj = evalPoly(self.problem.n, self.problem.lowerObj, sol)
        lowerOptObj, lowerOptVals, lowerStatus = solveLower(sol[:self.problem.n1], self.problem)

        if lowerStatus not in [101, 102]:
            self.log(1, f"ERROR {lowerStatus} ON LOWER PROBLEM.")
            sys.exit(1)

        if lowerObj - lowerOptObj < 0.001:
            self.log(5, f"NODE {self.get_node_ID()} IS BILEVEL FEASIBLE WITH SOLUTION {sol}.")
            self.log(5)

            if self.incumbentObj is None or self.get_objective_value() < self.incumbentObj:
                self.incumbentObj = self.get_objective_value()
                self.incumbentSol = sol
            return

        artificialSol = sol[:self.problem.n1] + lowerOptVals
        artificialObj = evalPoly(self.problem.n, self.problem.upperObj, artificialSol)
        if self.artificialIncumbentObj is None or artificialObj < self.artificialIncumbentObj:
            isUpperFeasible = True
            for p in self.problem.upperPoly:
                if evalPoly(self.problem.n, p, artificialSol) < 0:
                    isUpperFeasible = False
                    break
            if isUpperFeasible:
                self.artificialIncumbentObj = artificialObj
                self.artificialIncumbentSol = artificialSol

                with self.shared.lock:
                    self.shared.pendingSol = artificialSol

                self.log(5, f"NODE {self.get_node_ID()} FOUND ARTIFICIAL INCUMBENT {artificialSol}.")

                if self.incumbentObj is None or artificialObj < self.incumbentObj:
                    self.incumbentObj = artificialObj
                    self.incumbentSol = artificialSol

        if self.incumbentObj is not None:
            self.log.setFixed(f"## INCUMBENT AT SOLUTION {self.incumbentSol} WITH OBJECTIVE VALUE {self.incumbentObj}. RUNNING FOR {round(self.get_time()-self.startTime,2)}s.")
        else:
            self.log.setFixed(f"## NO INCUMBENT FOUND YET. RUNNING FOR {round(self.get_time() - self.startTime,2)}s.")
        
        if self.doModelReduction and hasFixed and len([x for x in fixed if x is not None]) == self.problem.n:
            self.add_local(constraint = [[0], [0]], sense="G", rhs=1) # FATHOM. 0*x > 1
            self.log(7, f"NODE {self.get_node_ID()} IS BILEVEL-INFEASIBLE AND HAS ALL VARIABLES FIXED. FATHOMING") 
            self.log(5)
            return
                
        if self.incumbentObj is not None and self.get_objective_value() > self.incumbentObj:
            self.add_local(constraint = [[0], [0]], sense="G", rhs=1) # FATHOM. 0*x > 1
            self.log(5, f"NODE {self.get_node_ID()} FATHOMED BY ARTIFICIAL INCUMBENT.")
            self.log(5)
            return

        problem2 = deepcopy(self.problem)
        prevCuts = []
        if self.get_node_data():
            prevCuts = self.get_node_data()["cuts"]

        for p in branchingPoly + prevCuts:
            problem2.addUpperPolyConstraint(p)

        solNotFixed = sol
        lowerOptValsNotFixed = lowerOptVals
        if self.doModelReduction and hasFixed:
            problem2 = fixAndCompactProblem(problem2, fixed)
            solNotFixed = [x for i,x in enumerate(solNotFixed) if fixed[i] is None]
            lowerOptValsNotFixed = [x for i,x in enumerate(lowerOptVals) if fixed[self.problem.n1+i] is None]

        lowerPolyHat = []
        for p in self.problem.lowerPoly:
            lowerPolyHat.append(fixAndCompactPoly(self.problem.n, fixVarPoly(self.problem.n, p, [None]*self.problem.n1 + lowerOptVals), fixed))

        lowerObjHat = [0.5 + evalPoly(self.problem.n, self.problem.lowerObj, [0]*self.problem.n1 + lowerOptVals) - self.problem.lowerObj[0]] + \
            [0]*self.problem.n1 + [-x for x in self.problem.lowerObj[1+self.problem.n1:]]
        if self.doModelReduction and hasFixed:
            lowerObjHat = fixAndCompactPoly(self.problem.n, lowerObjHat, fixed)

        self.cutgenTally["total"] += 1

        rr = self.initialR
        cut = None
        isEmpty = False
        while rr <= self.r:
            self.log(6, f"NODE {self.get_node_ID()} GENERATING CUT OF ORDER {rr} WITH SOLUTION {sol} AND IMPROVING SOLUTION {lowerOptVals}.")
            cutTimeLimit = None
            if self.timeLimit is not None:
                cutTimeLimit = self.startTime + self.timeLimit - self.get_time()
                if cutTimeLimit <= 0:
                    self.abort()
                    return
            cut = cutgen(rr, solNotFixed, problem2, lowerOptValsNotFixed, lowerObjHat, lowerPolyHat, verbosity=self.log.verbosity, logFile=self.logFile, timeLimit=cutTimeLimit)
            if cut[3] == ProblemStatus.DualInfeasible:
                isEmpty = True
                break
            if cut[2] == SolutionStatus.Optimal and cut[0] < -self.cutTol:
                break
            rr += 1

        if isEmpty:
            self.cutgenTally["empty"] += 1
            self.add_local(constraint = [[0], [0]], sense="G", rhs=1) # FATHOM. 0*x > 1
            self.log(5, f"NODE {self.get_node_ID()} IS INFEASIBLE. FATHOMING.")
            self.set_node_data({"cuts" : prevCuts, "branching" : branching, "wasFathomed": True})
            self.log(5)
            return

        if rr > self.r:
            self.cutgenTally["failed"] += 1
            self.add_local(constraint = [[0], [0]], sense="G", rhs=1) # FATHOM. 0*x > 1
            self.log(5, f"NODE {self.get_node_ID()} FATHOMED BECAUSE CUT GEN FAILED.")
            self.log(5)
            return

        self.cutgenTally["success"] += 1
        self.cutgenTally[f"success{rr}"] += 1

        cutPoly = raisePoly(cut[1], [x is not None for x in fixed])
        self.add_local(constraint = [self.varnames, cutPoly[1:]], sense="G", rhs=-cutPoly[0])

        self.log(5, f"NODE {self.get_node_ID()} FOUND CUT WITH DEPTH {cut[0]}.")
        
        self.log(6, cutPoly)
        self.log(5)

        self.set_node_data({"cuts" : prevCuts + [cutPoly], "branching" : branching})

class SharedState:
    """
    Class for sharing artificial incumbents between CutGenCallback and ArtificialIncumbentCallback
    """

    def __init__(self):
        self.pendingSol = None
        self.lock = threading.Lock()

class ArtificialIncumbentCallback(cplex.callbacks.HeuristicCallback):
    """
    Class for passing artificial incumbents to CPLEX
    """

    def __call__(self):
        with self.shared.lock:
            sol = self.shared.pendingSol
            self.shared.pendingSol = None
        if sol is None:
            return
        self.set_solution([list(range(self.n)), [float(v) for v in sol]])

def solve(problem, cutTol=0.001, r=2, initialR=1, doModelReduction=True, timeLimit=None, verbosity=0, logFile=None, fixedMessage=False):
    """
    Solve non-linear integer bilevel program.

    Parameters
    ----------
    problem : GenericProblemData or SOCProblemData
        problem data
    cutTol : float
        minimal allowed cut depth. the cut generation program will try to find a higher order cut if cut depth is smaller. (0.001 by default)
    r : int
        maximum order of Putinar relaxation to try (2 by default)
    initialR : int
        initial order of Putinar relaxation to try (1 by default)
    doModelReduction :  bool
        do model reduction when variables are fixed (True by default)
    timeLimit : float
        time limit in seconds for the problem optimization. Ignored if None
    verbosity : int
        verbosity level for logging (0 by default)
    logFile : TextIOBase
        file object for logging. If None, logs to sys.stdout
    fixedMessage : bool
        show fixed message for logging (False by default)

    Returns
    -------
    dict
        dictionary containing the problem solution information:
        
        - objective value
        - solution
        - CPLEX problem status
        - number of visited nodes
        - elapsed time
        - cut generation counts

        if time limit is reached, the objective value and solution correspond to the last found incumbent, which is not certified to be optimal.
    """

    log = VerboseLogger(verbosity, "## NO INCUMBENT FOUND YET", fixedMessage, logFile)
    
    p = cplex.Cplex()
    p.objective.set_sense(p.objective.sense.minimize)
    
    varnames = [f"x{i}" for i in range(problem.n1)] + [f"y{i}" for i in range(problem.n2)]
    p.variables.add(obj=problem.upperObj[1:problem.n+1], types=["I"]*problem.n, names=varnames, lb=[-cplex.infinity]*problem.n)
    
    cplexAddPolyConstraints(p, problem)
    p.parameters.mip.strategy.miqcpstrat.set(1)
    p.parameters.mip.strategy.heuristicfreq.set(-1)
    p.parameters.mip.strategy.presolvenode.set(-1)
    p.parameters.preprocessing.presolve.set(0)
    p.parameters.preprocessing.reduce.set(0)
    p.parameters.preprocessing.coeffreduce.set(0)
    p.parameters.preprocessing.boundstrength.set(0)
    p.parameters.preprocessing.aggregator.set(0)

    p.parameters.threads.set(1)
    p.parameters.mip.limits.cutpasses.set(-1)

    if timeLimit is not None:
        p.parameters.timelimit.set(timeLimit)

    cut_cb = p.register_callback(CutGenCallback)
    cut_cb.problem = problem
    cut_cb.varnames = varnames
    cut_cb.cutTol = cutTol
    cut_cb.r = r
    cut_cb.initialR = initialR
    cut_cb.log = log
    cut_cb.incumbentObj = None
    cut_cb.incumbentSol = None
    cut_cb.doModelReduction = doModelReduction
    cut_cb.logFile = logFile
    cut_cb.timeLimit = timeLimit

    cut_cb.cutgenTally = {
        "total" : 0,
        "failed" : 0,
        "success" : 0,
        "success1" : 0,
        "success2" : 0,
        "success3" : 0,
        "empty" : 0
    }
    
    branch_cb = p.register_callback(InfoBranchCallback)
    branch_cb.log = log

    shared = SharedState()
    cut_cb.shared = shared

    heur_cb = p.register_callback(ArtificialIncumbentCallback)
    heur_cb.shared = shared
    heur_cb.n = problem.n
    
    if verbosity < 1:
        p.set_results_stream(None)
    elif logFile is not None:
        p.set_results_stream(logFile)

    startTime = p.get_time()
    cut_cb.startTime = startTime
    p.solve()
    
    if cut_cb.incumbentObj is not None: # OPTIMAL
        data = {
            "objectiveValue" : cut_cb.incumbentObj,
            "solution" : cut_cb.incumbentSol,
            "problemStatus" : p.solution.get_status(),
            "nodes" : p.solution.progress.get_num_nodes_processed(),
            "time" : p.get_time() - startTime,
            "cutgenTally" : cut_cb.cutgenTally
        }
        return data
    else:
        data = {
            "objectiveValue" : None, 
            "solution" : None,
            "problemStatus" : p.solution.get_status(),
            "nodes" : p.solution.progress.get_num_nodes_processed(),
            "time" : p.get_time() - startTime,
            "cutgenTally" : cut_cb.cutgenTally
        }
        return data
