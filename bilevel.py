"""
Diego Laborda Gutiérrez
Non-linear Integer Bilevel Programming Solver
"""

from poly import *
import cplex
from cplex.callbacks import Context, ContextType, CallbackInfo
import numpy as np
import mosek
import mosek.fusion as mk
import mosek.fusion.pythonic
from mosek.fusion import ProblemStatus, SolutionStatus

import sys

def cplexAddPolyConstraints(model, problem):
    """
    Add all linear and quadratic constraints from problem to cplex model.

    Parameters
    ----------
    model : cplex.Cplex
        cplex model
    problem : ProblemData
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
            model.quadratic_constraints.add(rhs=-p[0], lin_expr=lin, quad_expr=quad, sense="L")
        else: 
            model.quadratic_constraints.add(rhs=-p[0], quad_expr=quad, sense="L")
    else:
        model.linear_constraints.add(rhs=[-p[0]], lin_expr=[lin], senses="L")

def solveLower(x, problem):
    """
    Solve lower problem at a fixed x solution.

    Parameters
    ----------
    x : list
        list of fixed x upper variables.
    problem : ProblemData
        problem data

    Returns
    -------
    float
        lower problem optimal objective value
    list
        lower problem optimal solution
    """
    
    lower = cplex.Cplex()
    lower.objective.set_sense(lower.objective.sense.minimize)
    varnames = [f"x{i}" for i in range(problem.n1)] + [f"y{i}" for i in range(problem.n2)]
    lower.variables.add(obj=problem.lowerObj[1:], types=["I"]*problem.n, names=varnames, lb=[-cplex.infinity]*problem.n)
    lower.linear_constraints.add(lin_expr=[[[i],[1]] for i in range(problem.n1)], rhs=x, senses=["E"]*problem.n1)

    for p in problem.lowerPoly:
        cplexAddPolyConstraint(lower, problem.n, p)

    lower.set_results_stream(None)
    lower.solve()

    return lower.solution.get_objective_value(), lower.solution.get_values()[problem.n1:]
    

class ProblemData:
    """
    Class to contain all problem data: number of upper and lower variables, upper and lower constraints, upper and lower objective functions.
    """

    def __init__(self, n1, n2, upperPoly, lowerPoly, upperObj, lowerObj):
        self.n1 = n1
        self.n2 = n2
        self.n = n1 + n2
        self.upperPoly = upperPoly[:]
        self.lowerPoly = lowerPoly[:]
        self.upperObj = upperObj[:]
        self.lowerObj = lowerObj[:]

def cutgen(r, xstar, problem, yhat, eps=0.5):
    """
    Generate disjunctive cut to separate xstar from bilevel feasible region.

    Parameters
    ----------
    r : int
        order of Putinar relaxation
    xstar : list
        list of variable values to separate
    problem : ProblemData
        problem data
    yhat : list
        list of variable values of improving lower problem solution
    eps : float, optional
        amount to inflate bilevel-free set (0.5 by default, should in (0,1))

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
    allPoly = problem.upperPoly + problem.lowerPoly

    rAll = [ceil(degree(p, problem.n)/2) for p in allPoly]
    rLower = [ceil(degree(p, problem.n)/2) for p in problem.lowerPoly]

    rG = ceil(degree(problem.lowerObj, problem.n)/2)

    lowerObjTemp = problem.lowerObj[:]
    lowerObjTemp[0] -= evalPoly(problem.n, lowerObjTemp, [0]*problem.n1 + yhat)

    m1 = len(problem.upperPoly)
    m2 = len(problem.lowerPoly)
    m = m1 + m2

    lowerPolyHat = []
    for j in range(m2):
        temp = [0]*len(problem.lowerPoly[j])
        for i in range(len(temp)):
            alpha = grlex(i,problem.n)
            if (alpha[problem.n1:] > 0).any():
                continue

            p = diffPolyMon(problem.n, problem.lowerPoly[j], alpha)
            temp[i] = evalPoly(problem.n, p, [0]*problem.n1 + yhat) / exponentFactorial(alpha)

        temp[0] -= eps
        lowerPolyHat.append(temp)
    
    M = mk.Model()
    #M.setLogHandler(sys.stdout)
    #M.setSolverParam("log", 10)

    alpha = M.variable(s(2*r, problem.n), mk.Domain.unbounded())

    LambdaG = M.variable(f"LambdaG", mk.Domain.inPSDCone(s(r, problem.n)))
    Lambda = [M.variable(f"Lambda{j}", mk.Domain.inPSDCone(s(r, problem.n))) for j in range(m2)]
    
    GammaG = M.variable(f"GammaG", mk.Domain.inPSDCone(s(r-rG, problem.n)))
    Gamma = [M.variable(f"Gamma{j}", mk.Domain.inPSDCone(s(r-rLower[j], problem.n))) for j in range(m2)]

    DeltaG = [M.variable(f"DeltaG-{i}", mk.Domain.inPSDCone(s(r-rAll[i], problem.n))) for i in range(m)] 
    Delta = [[ M.variable(f"Delta{j}-{i}", mk.Domain.inPSDCone(s(r-rAll[i], problem.n))) for i in range(m)] for j in range(m2)]

    zstar = u(xstar, 2*r)
    M.objective(mk.ObjectiveSense.Minimize, mk.Expr.dot(alpha, zstar))
    
    M.constraint(alpha == localizingConjugate(r,r,problem.n,[1],LambdaG) - \
                          localizingConjugate(r - rG,r,problem.n,lowerObjTemp,GammaG) - \
                          sum([localizingConjugate(r-rAll[i],r,problem.n,allPoly[i],DeltaG[i]) for i in range(m)])
                )
    
    for j in range(m2):
        M.constraint(alpha == localizingConjugate(r,r,problem.n,[1],Lambda[j]) + \
                              localizingConjugate(r-rLower[j],r,problem.n,lowerPolyHat[j],Gamma[j]) - \
                              sum([localizingConjugate(r-rAll[i],r,problem.n,allPoly[i],Delta[j][i]) for i in range(m)])
                    )
    
    M.constraint(mk.Expr.vstack(1,alpha[1:problem.n+1]), mk.Domain.inQCone())
    
    M.constraint(alpha[problem.n+1:] == 0) # corte lineal
    
    M.solve()

    if M.getPrimalSolutionStatus() != mk.SolutionStatus.Optimal:
        #print(f"MOSEK Solution Status not optimal: {M.getPrimalSolutionStatus()}")
        return None, None, M.getPrimalSolutionStatus(), M.getProblemStatus()

    return M.primalObjValue(), -alpha.level()[:problem.n+1], M.getPrimalSolutionStatus(), M.getProblemStatus()

class InfoBranchCallback(cplex.callbacks.BranchCallback):
    """
    Branch Callback to attach the previously generated cuts and branching information to each node of the B&B tree.
    """
    
    def __call__(self):
        # Current node ID becomes the parent ID for generated children
        current_node_id = self.get_node_ID()
        
        # Retrieve parent history if it exists, or start fresh at root
        parent_data = self.get_node_data() or {"cuts": [], "branching": []}
        
        for i in range(self.get_num_branches()):
            objective_estimate, variables = self.get_branch(i)
            
            # Pack current node ID as parent ID into child node_data
            child_node_data = {
                "cuts": parent_data["cuts"],
                "branching": parent_data["branching"] + variables
            }
            
            # Create branch with explicit node_data attached
            self.make_branch(
                objective_estimate, variables=variables,
                node_data=child_node_data
            )

class CutGenCallback(cplex.callbacks.LazyConstraintCallback):
    """
    Constraint Callback to generate locally valid cuts at each bilevel-infeasible node.
    """
    
    def __call__(self):
        sol = self.get_values(self.varnames)

        isIntegral = True
        for x in sol:
            frac = 0.5 - abs((x%1) - 0.5)
            if frac > 0.001:
                isIntegral = False
                break

        if not isIntegral:
            return
        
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
        
        for i in range(self.problem.n):
            if i in lb.keys():
                branchingPoly.append([lb[i]] + [-1 if j==i else 0 for j in range(self.problem.n)])
            if i in ub.keys():
                branchingPoly.append([-ub[i]] + [1 if j==i else 0 for j in range(self.problem.n)])
        
        lowerObj = evalPoly(self.problem.n, self.problem.lowerObj, sol)
        lowerOptObj, lowerOptVals = solveLower(sol[:self.problem.n1], self.problem)

        if lowerObj - lowerOptObj < 0.001:
            return

        problem2 = deepcopy(self.problem)
        prevCuts = []
        if self.get_node_data():
            prevCuts = self.get_node_data()["cuts"]
        problem2.upperPoly = problem2.upperPoly + branchingPoly + prevCuts

        rr = self.initialR
        cut = None
        isEmpty = False
        while rr <= self.r:
            print(f"GENERATING CUT OF ORDER {rr} WITH SOLUTION {sol} AND IMPROVING SOLUTION {lowerOptVals}.")
            cut = cutgen(rr, sol, problem2, lowerOptVals)
            if cut[3] == ProblemStatus.DualInfeasible:
                isEmpty = True
                break
            if cut[2] == SolutionStatus.Optimal and cut[0] < -self.cutTol:
                break
            rr += 1

        if isEmpty:
            self.add_local(constraint = [[0], [0]], sense="G", rhs=1) # FATHOM. 0*x > 1
            print("NODE IS INFEASIBLE. FATHOMING.")
            print()
            return

        if rr > self.r:
            self.add_local(constraint = [[0], [0]], sense="G", rhs=1) # FATHOM. 0*x > 1
            print("CUT GEN FAILED. FATHOMING NODE")
            print()
            return

        print(f"FOUND CUT WITH DEPTH {cut[0]}.")
        print()
        
        cutPoly = list(cut[1])
        self.add_local(constraint = [self.varnames, cutPoly[1:]], sense="L", rhs=-cutPoly[0])

        self.set_node_data({"cuts" : prevCuts + [cutPoly], "branching" : branching})

def solve(problem, cutTol=0.001, r=2, initialR=1):
    """
    Solve non-linear integer bilevel program.

    Parameters
    ----------
    problem : ProblemData
        problem data
    cutTol : float
        minimal allowed cut depth. the cut generation program will try to find a higher order cut if cut depth is smaller. (0.001 by default)
    r : int
        maximum order of Putinar relaxation to try (2 by default)
    initialR : int
        initial order of Putinar relaxation to try (1 by default)
    """
    
    p = cplex.Cplex()
    p.objective.set_sense(p.objective.sense.minimize)
    
    varnames = [f"x{i}" for i in range(problem.n1)] + [f"y{i}" for i in range(problem.n2)]
    p.variables.add(obj=problem.upperObj[1:], types=["I"]*problem.n, names=varnames, lb=[-cplex.infinity]*problem.n)
    
    cplexAddPolyConstraints(p, problem)
    p.parameters.mip.strategy.miqcpstrat.set(1)

    cut_cb = p.register_callback(CutGenCallback)
    cut_cb.problem = problem
    cut_cb.varnames = varnames
    cut_cb.cutTol = cutTol
    cut_cb.r = r
    cut_cb.initialR = initialR
    
    branch_cb = p.register_callback(InfoBranchCallback)

    p.solve()

    if p.solution.get_status() == 101: # OPTIMAL
        return p.solution.get_objective_value(), p.solution.get_values(), p.solution.get_status()
    else:
        return None, None, p.solution.get_status()
