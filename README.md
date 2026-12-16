# Integer Polynomial Bilevel Programming Solver

This repository stores the code, problem instances and solution data corresponding to the paper [On Moment-SOS Disjunctive Cuts for Integer Polynomial Bilevel Optimization](https://arxiv.org/abs/2612.03483) by Blanco et al.
The repository's structure is as follows:
- `instances/`: Directory containing problem instances. Each instance corresponds to a `.prob` file.
- `results/`: Directory containing instance solution results. Each instance's results correspond to a `.sol` file with the same name as the instance's `.prob` file.
- `instancegen.py`: Python script for generating the instance files in `instances` according to the procedure presented in Blanco et al.
- `results.py`: Python script for collecting all `.sol` file information into a `.csv` file.
- `runinstances.py`: Python script to run all instance files in parallel.
- `poly.py`: Python file containing all polynomial utilities.
- `bilevel.py`: Python file for integer polynomial problem solving.
- `test.py`: Python script to run single instances.

## Dependencies

Solving any bilevel problem through `bilevel.py`'s utilities requires both MOSEK and CPLEX, along with their Python APIs.

## Instance Format

Each `.prob` file describes an integer polynomial bilevel problem as described in Blanco et al. They have the following structure

    <n1> <n2>
    upper
    <upper objective function>
    <upper constraint>
    <upper constraint>
    ...
    lower
    <lower objective function>
    <lower constraint>
    <lower constraint>
    ...
    end

`n1` and `n2` are the numbers of scalar upper and lower variables, respectively. `upper objective function`, `upper constraint`, `lower objective function` and `lower constraint` are each a line of the file describing a polynomial constraint. The format of these lines is simply the polynomial's coefficient list in *grlex* order, separated by spaces. Even though they are ignored, `upper objective function` and `lower objective function` include the constant term in the polynomial as the first element in the coefficient list, which is 0 in every instance. Everything after `end` is ignored by the scripts in this repository.

## Usage

In order to replicate the results from the paper, execute `runinstances.py` and then `results.py`.

The instances in `instances/` can be generated running `instancegen.py`, but since Python's `hash` function is not deterministic, the generated instances might not be the same as the ones in `instances/`.
The seed used to generate each instance is present in its `.prob` file.

In order to run a single instance, run `python test.py <file> <verb> <modelReduction>` or `python test.py <file> <verb> <modelReduction> <lb> <ub>`, where
- `file` is  the path to the `.prob` file containing the problem instance.
- `verb`is the integer verbosity level (0 for no logging, 10 for max verbosity)
- `modelReduction` determines whether to perform model reduction (1 for Yes, 0 for No)
- `lb` is an additional integer lower bound for all variables
- `ub` is an additional integer upper bound for all variables

In Python, a `GenericProblemData` or `SOCProblemData` object representing a bilevel problem can be passed to the `solve` method present in `bilevel.py` to solve said problem.

A problem represented by a `GenericProblemData` allows arbitrary degree multivariate polynomial constraints, while using `SOCProblemData` allows only affine constraints or quadratic polynomial constraints resulting from SOCP constraints. However, because of CPLEX's limitations, only quadratic constraints are currently supported.
A `SOCProblemData` problem is solved using the lighter *hybrid* method described in in Blanco et al. Currently, only convex quadratic polynomials are allowed for `SOCProblemData` problems.
Lastly, both objective functions in any bilevel problem are assumed to be linear and `bilevel.py` currently ignores any higher-order terms.

### Example

The following example code solves the bilevel problem present in Examples 1 and 2 in Blanco et al. Leader and follower level constraints are added through the methods `addUpperPolyConstraint` and `addLowerPolyConstraint` respectively. Said constraint imposes that the polynomial passed to these methods is non-negative. 
Polynomial constraints and objectives are formatted as coefficient arrays in *grlex* order. That is, the coefficients are arranged in groups according to their monomials' degree. These groups are arranged by ascending degree and the monomials inside each group are ordered lexicographically.

    from bilevel import *
  
    # Number of leader variables: 1 (x)
    # Number of follower variables: 1 (y)
    # Leader objective: f(x,y) = 2x + y
    # Follower objective: g(x,y) = y
    problem = GenericProblemData(1, 1, [0,2,1], [0,0,1])
  
    # Upper constraint x >= y²  <--> 0 + 1x + 0y + 0x² + 0xy - 1y² >= 0
    problem.addUpperPolyConstraint([0,1,0,0,0,-1])
  
    # Upper constraint y <= 0 <--> 0 + 0x - 1y >= 0
    problem.addUpperPolyConstraint([0,0,-1])
  
    # Lower constraint x² + y² <= 25 <--> 25 + 0x + 0y - 1x² + 0xy - 1y² >= 0
    problem.addLowerPolyConstraint([25,0,0,-1,0,-1])
  
    # Solve problem (with default parameters and no logging)
    sol = solve(problem)
  
    print(sol["solution"])
    # x=5 and y=0 is optimal for the bilevel problem

A corresponding `.prob` file for this problem would be the following:

    1 1
    upper
    0 2 1
    0 1 0 0 0 -1
    lower
    0 0 1
    25 0 0 -1 0 -1
    end
    
## Citation

If this repository is used in other work, please cite the accompanying paper.
The final journal citation and repository DOI can be added here after
publication and archival release.

## License

The authors' original software and repository content are distributed under
the BSD 3-Clause License. See `LICENSE` for the complete terms.

The license does not cover MOSEK, CPLEX, or other third-party software. Users
must install those packages and obtain the corresponding licenses separately.
