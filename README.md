# Inverse Assignment Problem Solver

This project implements a solver for the **inverse assignment problem** using **CVXPY**.
Given a target cost matrix $C_{target}$ and an assignment $X^*$, the goal is to find a cost matrix $C$ that is close to $C_{target}$ under some norm ($L_2$, $L_1$, or $L_\infty$) such that $X^*$ is an optimal assignment for $C$.

## Requirements
*   Python 3
*   `cvxpy`
*   `scipy`
*   `numpy`
*   `pandas` (for results export)
*   `torch` (for tracking solver)

Results can be reproduced by installing dependencies:
```bash
pip install cvxpy scipy numpy pandas torch
```

## Structure
*   `inverse_assignment.py`: Contains the `solve_inverse_assignment` function.
*   `test_inverse_assignment.py`: Test script to generate random problems, run solvers, and verify optimality.
*   `solver_tracking.py`: Iterative LAP solver with history tracking.
*   `test_tracking.py`: Test suite for the tracking solver.

## Usage
Run the test script to verify the implementation and generate results:

```bash
python3 dynamic/inverse/test_inverse_assignment.py
```

To run the tracking solver tests:

```bash
python3 dynamic/inverse/test_tracking.py
```

## Analysis & Results

We tested the solver on random problems of sizes $n \in \{5, 10, 20, 50\}$.
*   **Target**: Random $C_{target} \in [0, 1]^{n \times n}$.
*   **Assignment**: Random permutation $X^*$.
*   **Verification**: Used `scipy.optimize.linear_sum_assignment` to ensure $X^*$ is optimal for the recovered $C$.

### Summary Table

| Size | Norm | Status | Time (s) | Optimality Verified |
|------|------|--------|----------|---------------------|
| 5    | L2   | Optimal| ~0.01    | Yes                 |
| 5    | L1   | Optimal| ~0.01    | Yes                 |
| 5    | Linf | Optimal| ~0.01    | Yes                 |
| 10   | L2   | Optimal| ~0.03    | Yes                 |
| 10   | L1   | Optimal| ~0.03    | Yes                 |
| 10   | Linf | Optimal| ~0.06    | Yes                 |
| 20   | L2   | Optimal| ~0.12    | Yes                 |
| 20   | L1   | Optimal| ~0.14    | Yes                 |
| 20   | Linf | Optimal| ~0.13    | Yes                 |
| 50   | L2   | Optimal| ~0.98    | Yes                 |
| 50   | L1   | Optimal| ~1.06    | Yes                 |
| 50   | Linf | Optimal| ~1.05    | Yes                 |

### Example Matrices (Size $n=5$)

**Target Assignment $X^*$ (Indices)**:
`[1 4 3 2 0]` (i.e., row 0 -> col 1, row 1 -> col 4, etc.)

**Target Cost Matrix $C_{target}$**:
```
[[0.409 0.297 0.456 0.467 0.542]
 [0.796 0.515 0.012 0.278 0.763]
 [0.543 0.292 0.251 0.912 0.042]
 [0.492 0.093 0.244 0.734 0.028]
 [0.255 0.962 0.689 0.638 0.   ]]
```

#### $L_2$ Norm Result
**Recovered $C$**:
```
[[0.441 0.226 0.456 0.506 0.542]
 [0.796 0.515 0.196 0.557 0.3  ]
 [0.543 0.314 0.251 0.594 0.337]
 [0.492 0.141 0.06  0.734 0.164]
 [0.223 0.962 0.689 0.638 0.032]]
```
*Observation*: Smooth adjustments distributed across the matrix.

#### $L_1$ Norm Result
**Recovered $C$**:
```
[[ 0.409  0.251  0.456  0.489  0.542]
 [ 0.796  0.515  0.04   0.278 -0.121]
 [ 0.543  0.292  0.251  0.453  0.071]
 [ 0.492  0.13   0.146  0.734  0.028]
 [ 0.255  0.962  0.689  0.638  0.   ]]
```
*Observation*: Sparse changes. Some off-diagonal elements are modified to enforce dominance constraints, sometimes resulting in negative values (which is valid for LAP costs).

#### $L_\infty$ Norm Result
**Recovered $C$**:
```
[[ 0.483  0.12   0.435  0.611  0.564]
 [ 0.786  0.564  0.289  0.617  0.424]
 [ 0.615  0.427  0.371  0.573  0.381]
 [ 0.506  0.231 -0.014  0.732  0.274]
 [ 0.125  0.85   0.593  0.65   0.232]]
```
*Observation*: The maximum element-wise deviation is minimized. This "flat" adjustment often pushes many constraints to be active.

## Iterative LAP Solver Trace

We instrumented the custom iterative LAP solver (`solver_tracking.py`) to trace the execution steps. 
Below is a trace for the following 4x4 instance:

**Cost Matrix C**:
```
[[2. 3. 1. 1.]
 [5. 8. 3. 2.]
 [4. 9. 5. 1.]
 [8. 7. 8. 4.]]
```

### Execution History

#### Iteration 1
**Status**: Searching for entering edge...
**Current Assignment X**:
```
[[1 0 0 0]
 [0 1 0 0]
 [0 0 1 0]
 [0 0 0 1]]
```

**Reduced Costs B**:
```
[[ 0. -5. -4. -3.]
 [ 3.  0. -2. -2.]
 [ 2.  1.  0. -3.]
 [ 6. -1.  3.  0.]]
```
> **Action**: Selected entering edge (row 0, col 1) with reduced cost -5.00
> **Action**: No augmenting path. Dual update with epsilon = 3.00

**Updated U**:
```
[0. 3. 0. 0.]
```
**Updated V**:
```
[2. 5. 5. 4.]
```

#### Iteration 2
**Status**: Searching for entering edge...
**Current Assignment X**:
```
[[1 0 0 0]
 [0 1 0 0]
 [0 0 1 0]
 [0 0 0 1]]
```
**Reduced Costs B**:
```
[[ 0. -2. -4. -3.]
 [ 0.  0. -5. -5.]
 [ 2.  4.  0. -3.]
 [ 6.  2.  3.  0.]]
```
> **Action**: Selected entering edge (row 0, col 1) with reduced cost -2.00
> **Action**: Augmented path found! Adjusted V by 2.00

**New Assignment X**:
```
[[0 1 0 0]
 [1 0 0 0]
 [0 0 1 0]
 [0 0 0 1]]
```

#### Iteration 3
**Status**: Searching for entering edge...
**Current Assignment X**:
```
[[0 1 0 0]
 [1 0 0 0]
 [0 0 1 0]
 [0 0 0 1]]
```
**Reduced Costs B**:
```
[[ 0.  0. -4. -3.]
 [ 0.  2. -5. -5.]
 [ 2.  6.  0. -3.]
 [ 6.  4.  3.  0.]]
```
> **Action**: Selected entering edge (row 1, col 2) with reduced cost -5.00
> **Action**: No augmenting path. Dual update with epsilon = 2.00

**Updated U**:
```
[0. 3. 2. 0.]
```
**Updated V**:
```
[2. 3. 3. 4.]
```

#### Iteration 4
**Status**: Searching for entering edge...
**Current Assignment X**:
```
[[0 1 0 0]
 [1 0 0 0]
 [0 0 1 0]
 [0 0 0 1]]
```
**Reduced Costs B**:
```
[[ 0.  0. -2. -3.]
 [ 0.  2. -3. -5.]
 [ 0.  4.  0. -5.]
 [ 6.  4.  5.  0.]]
```
> **Action**: Selected entering edge (row 1, col 2) with reduced cost -3.00
> **Action**: Augmented path found! Adjusted V by 3.00

**New Assignment X**:
```
[[0 1 0 0]
 [0 0 1 0]
 [1 0 0 0]
 [0 0 0 1]]
```

#### Iteration 5
**Status**: Searching for entering edge...
**Current Assignment X**:
```
[[0 1 0 0]
 [0 0 1 0]
 [1 0 0 0]
 [0 0 0 1]]
```
**Reduced Costs B**:
```
[[ 0.  0.  1. -3.]
 [ 0.  2.  0. -5.]
 [ 0.  4.  3. -5.]
 [ 6.  4.  8.  0.]]
```
> **Action**: Selected entering edge (row 1, col 3) with reduced cost -5.00
> **Action**: No augmenting path. Dual update with epsilon = 4.00

**Updated U**:
```
[0. 3. 2. 4.]
```
**Updated V**:
```
[2. 3. 0. 0.]
```

#### Iteration 6
**Status**: Searching for entering edge...
**Current Assignment X**:
```
[[0 1 0 0]
 [0 0 1 0]
 [1 0 0 0]
 [0 0 0 1]]
```
**Reduced Costs B**:
```
[[ 0.  0.  1.  1.]
 [ 0.  2.  0. -1.]
 [ 0.  4.  3. -1.]
 [ 2.  0.  4.  0.]]
```
> **Action**: Selected entering edge (row 1, col 3) with reduced cost -1.00
> **Action**: No augmenting path. Dual update with epsilon = 1.00

**Updated U**:
```
[1. 3. 3. 5.]
```
**Updated V**:
```
[ 1.  2.  0. -1.]
```

#### Iteration 7
**Status**: Searching for entering edge...
**Current Assignment X**:
```
[[0 1 0 0]
 [0 0 1 0]
 [1 0 0 0]
 [0 0 0 1]]
```
**Reduced Costs B**:
```
[[ 0.  0.  0.  1.]
 [ 1.  3.  0.  0.]
 [ 0.  4.  2. -1.]
 [ 2.  0.  3.  0.]]
```
> **Action**: Selected entering edge (row 2, col 3) with reduced cost -1.00
> **Action**: Augmented path found! Adjusted V by 1.00

**New Assignment X**:
```
[[1 0 0 0]
 [0 0 1 0]
 [0 0 0 1]
 [0 1 0 0]]
```

#### Iteration 8
**Status**: Searching for entering edge...
**Current Assignment X**:
```
[[1 0 0 0]
 [0 0 1 0]
 [0 0 0 1]
 [0 1 0 0]]
```
**Reduced Costs B**:
```
[[0. 0. 0. 2.]
 [1. 3. 0. 1.]
 [0. 4. 2. 0.]
 [2. 0. 3. 1.]]
```

### Termination
> **Result**: No negative reduced costs found. Optimal solution reached.

**Final Assignment X**:
```
[[1 0 0 0]
 [0 0 1 0]
 [0 0 0 1]
 [0 1 0 0]]
```
**Final Standard Potentials U**:
```
[1. 3. 3. 5.]
```
**Final Standard Potentials V**:
```
[ 1.  2.  0. -2.]
```
**Total Cost**: 13.0

## Conclusion
The solvers correctly recover cost matrices that satisfy the optimality conditions for $X^*$. The $L_2$ norm provides smooth, distributed changes; $L_1$ provides sparse changes; and $L_\infty$ minimizes the worst-case deviation. The implementation scales reasonably well (approx. 1 second for $n=50$).

## Suboptimal Assignment Experiment

We performed an experiment to demonstrate the inverse solver's capability:
1.  **Solve $C_{target}$ (the 4x4 example)**: Trace the solver and pick a **suboptimal** intermediate assignment $X'$ (from Iteration 7).
2.  **Inverse Solve**: Find a new cost matrix $C$ close to $C_{target}$ such that $X'$ becomes **optimal**.
3.  **Re-Solve $C$**: Verify if the solver finds $X'$ (or an equivalent optimal assignment) on the new matrix.

### 1. Selected Suboptimal Assignment $X'$
From the original trace, we selected the assignment from Iteration 7:
```
[[0 1 0 0]
 [0 0 1 0]
 [1 0 0 0]
 [0 0 0 1]]
```

### 2. Recovered Cost Matrix $C$
Using the $L_2$ norm inverse solver, we obtained:
```
[[2.17 2.83 1.   1.  ]
 [5.   8.   3.   2.  ]
 [3.83 9.   5.   1.17]
 [8.   7.17 8.   3.83]]
```

### 3. Re-Solve Results
Running the iterative solver on $C$ produced a final assignment $X_{final}$:
```
[[1 0 0 0]
 [0 0 1 0]
 [0 0 0 1]
 [0 1 0 0]]
```

**Observation**:
*   $X_{final} \neq X'$
*   **Cost of $X_{final}$**: 13.5000
*   **Cost of $X'$**: 13.5000

**Conclusion**: The inverse solver successfully made $X'$ an optimal solution (verified by cost). However, since the optimal assignment is not unique for this $C$, the solver converged to a different (but cost-equivalent) permutation.

## Second Example Trace

We trace the solver on the following matrix:

**Cost Matrix C**:
```
[[3. 2. 1. 1.]
 [5. 8. 3. 2.]
 [3. 9. 5. 2.]
 [8. 8. 8. 3.]]
```

### Execution History

#### Iteration 1
**Status**: Searching for entering edge...
**Current Assignment X**:
```
[[1 0 0 0]
 [0 1 0 0]
 [0 0 1 0]
 [0 0 0 1]]
```

**Reduced Costs B**:
```
[[ 0. -6. -4. -2.]
 [ 2.  0. -2. -1.]
 [ 0.  1.  0. -1.]
 [ 5.  0.  3.  0.]]
```

> **Action**: Selected entering edge (row 0, col 1) with reduced cost -6.00
> **Action**: No augmenting path. Dual update with epsilon = 2.00
**Updated U**:
```
[0. 2. 0. 0.]
```

**Updated V**:
```
[3. 6. 5. 3.]
```

#### Iteration 2
**Status**: Searching for entering edge...
**Current Assignment X**:
```
[[1 0 0 0]
 [0 1 0 0]
 [0 0 1 0]
 [0 0 0 1]]
```

**Reduced Costs B**:
```
[[ 0. -4. -4. -2.]
 [ 0.  0. -4. -3.]
 [ 0.  3.  0. -1.]
 [ 5.  2.  3.  0.]]
```

> **Action**: Selected entering edge (row 0, col 1) with reduced cost -4.00
> **Action**: Augmented path found! Adjusted V by 4.00
**New Assignment X**:
```
[[0 1 0 0]
 [1 0 0 0]
 [0 0 1 0]
 [0 0 0 1]]
```

#### Iteration 3
**Status**: Searching for entering edge...
**Current Assignment X**:
```
[[0 1 0 0]
 [1 0 0 0]
 [0 0 1 0]
 [0 0 0 1]]
```

**Reduced Costs B**:
```
[[ 0.  0. -4. -2.]
 [ 0.  4. -4. -3.]
 [ 0.  7.  0. -1.]
 [ 5.  6.  3.  0.]]
```

> **Action**: Selected entering edge (row 0, col 2) with reduced cost -4.00
> **Action**: No augmenting path. Dual update with epsilon = 4.00
**Updated U**:
```
[0. 6. 4. 0.]
```

**Updated V**:
```
[-1.  2.  1.  3.]
```

#### Iteration 4
**Status**: Searching for entering edge...
**Current Assignment X**:
```
[[0 1 0 0]
 [1 0 0 0]
 [0 0 1 0]
 [0 0 0 1]]
```

**Reduced Costs B**:
```
[[ 4.  0.  0. -2.]
 [ 0.  0. -4. -7.]
 [ 0.  3.  0. -5.]
 [ 9.  6.  7.  0.]]
```

> **Action**: Selected entering edge (row 0, col 3) with reduced cost -2.00
> **Action**: No augmenting path. Dual update with epsilon = 6.00
**Updated U**:
```
[0. 6. 4. 6.]
```

**Updated V**:
```
[-1.  2.  1. -3.]
```

#### Iteration 5
**Status**: Searching for entering edge...
**Current Assignment X**:
```
[[0 1 0 0]
 [1 0 0 0]
 [0 0 1 0]
 [0 0 0 1]]
```

**Reduced Costs B**:
```
[[ 4.  0.  0.  4.]
 [ 0.  0. -4. -1.]
 [ 0.  3.  0.  1.]
 [ 3.  0.  1.  0.]]
```

> **Action**: Selected entering edge (row 1, col 2) with reduced cost -4.00
> **Action**: Augmented path found! Adjusted V by 4.00
**New Assignment X**:
```
[[0 1 0 0]
 [0 0 1 0]
 [1 0 0 0]
 [0 0 0 1]]
```

#### Iteration 6
**Status**: Searching for entering edge...
**Current Assignment X**:
```
[[0 1 0 0]
 [0 0 1 0]
 [1 0 0 0]
 [0 0 0 1]]
```

**Reduced Costs B**:
```
[[ 4.  0.  4.  4.]
 [ 0.  0.  0. -1.]
 [ 0.  3.  4.  1.]
 [ 3.  0.  5.  0.]]
```

> **Action**: Selected entering edge (row 1, col 3) with reduced cost -1.00
> **Action**: No augmenting path. Dual update with epsilon = 3.00
**Updated U**:
```
[3. 6. 4. 9.]
```

**Updated V**:
```
[-1. -1. -3. -6.]
```

### Termination
> **Result**: No negative reduced costs found. Optimal solution reached.
**Final Assignment X**:
```
[[0 1 0 0]
 [0 0 1 0]
 [1 0 0 0]
 [0 0 0 1]]
```

**Final Standard Potentials U**:
```
[3. 6. 4. 9.]
```

**Final Standard Potentials V**:
```
[-1. -1. -3. -6.]
```

**Total Cost**: 11.0
## Solved with Warm Start

**Cost Matrix C**:
```
[[2. 3. 1. 1.]
 [5. 8. 3. 2.]
 [4. 9. 5. 1.]
 [8. 7. 8. 4.]]
```

**Warm Start X**:
```
[[0 1 0 0]
 [0 0 1 0]
 [1 0 0 0]
 [0 0 0 1]]
```

**Warm Start U**:
```
[3. 6. 4. 9.]
```

### Execution History (Warm Start)

#### Iteration 1
**Status**: Searching for entering edge...
**Current Assignment X**:
```
[[0 1 0 0]
 [0 0 1 0]
 [1 0 0 0]
 [0 0 0 1]]
```

**Reduced Costs B**:
```
[[-1.  0.  1.  3.]
 [-1.  2.  0.  1.]
 [ 0.  5.  4.  2.]
 [-1. -2.  2.  0.]]
```

> **Action**: Selected entering edge (row 3, col 1) with reduced cost -2.00
> **Action**: No augmenting path. Dual update with epsilon = 1.00
**Updated U**:
```
[4. 6. 4. 9.]
```

**Updated V**:
```
[ 0. -1. -3. -5.]
```

#### Iteration 2
**Status**: Searching for entering edge...
**Current Assignment X**:
```
[[0 1 0 0]
 [0 0 1 0]
 [1 0 0 0]
 [0 0 0 1]]
```

**Reduced Costs B**:
```
[[-2.  0.  0.  2.]
 [-1.  3.  0.  1.]
 [ 0.  6.  4.  2.]
 [-1. -1.  2.  0.]]
```

> **Action**: Selected entering edge (row 3, col 1) with reduced cost -1.00
> **Action**: No augmenting path. Dual update with epsilon = 1.00
**Updated U**:
```
[5. 7. 4. 9.]
```

**Updated V**:
```
[ 0. -2. -4. -5.]
```

#### Iteration 3
**Status**: Searching for entering edge...
**Current Assignment X**:
```
[[0 1 0 0]
 [0 0 1 0]
 [1 0 0 0]
 [0 0 0 1]]
```

**Reduced Costs B**:
```
[[-3.  0.  0.  1.]
 [-2.  3.  0.  0.]
 [ 0.  7.  5.  2.]
 [-1.  0.  3.  0.]]
```

> **Action**: Selected entering edge (row 0, col 0) with reduced cost -3.00
> **Action**: No augmenting path. Dual update with epsilon = 2.00
**Updated U**:
```
[5. 7. 6. 9.]
```

**Updated V**:
```
[-2. -2. -4. -5.]
```

#### Iteration 4
**Status**: Searching for entering edge...
**Current Assignment X**:
```
[[0 1 0 0]
 [0 0 1 0]
 [1 0 0 0]
 [0 0 0 1]]
```

**Reduced Costs B**:
```
[[-1.  0.  0.  1.]
 [ 0.  3.  0.  0.]
 [ 0.  5.  3.  0.]
 [ 1.  0.  3.  0.]]
```

> **Action**: Selected entering edge (row 0, col 0) with reduced cost -1.00
> **Action**: Augmented path found! Adjusted V by 1.00
**New Assignment X**:
```
[[1 0 0 0]
 [0 0 1 0]
 [0 0 0 1]
 [0 1 0 0]]
```

#### Iteration 5
**Status**: Searching for entering edge...
**Current Assignment X**:
```
[[1 0 0 0]
 [0 0 1 0]
 [0 0 0 1]
 [0 1 0 0]]
```

**Reduced Costs B**:
```
[[0. 0. 0. 1.]
 [1. 3. 0. 0.]
 [1. 5. 3. 0.]
 [2. 0. 3. 0.]]
```

#### Termination
> **Result**: No negative reduced costs found. Optimal solution reached.
**Final Assignment X**:
```
[[1 0 0 0]
 [0 0 1 0]
 [0 0 0 1]
 [0 1 0 0]]
```

**Total Cost**: 13.0
## Solved with Warm Start

**Cost Matrix C**:
```
[[2. 3. 1. 1.]
 [5. 8. 3. 2.]
 [4. 9. 5. 1.]
 [8. 7. 8. 4.]]
```

**Warm Start X**:
```
[[0 1 0 0]
 [0 0 1 0]
 [1 0 0 0]
 [0 0 0 1]]
```

**Warm Start U**:
```
[0. 3. 2. 5.]
```

### Execution History (Warm Start)

#### Iteration 1
**Status**: Searching for entering edge...
**Current Assignment X**:
```
[[0 1 0 0]
 [0 0 1 0]
 [1 0 0 0]
 [0 0 0 1]]
```

**Reduced Costs B**:
```
[[ 0.  0.  1.  2.]
 [ 0.  2.  0.  0.]
 [ 0.  4.  3.  0.]
 [ 1. -1.  3.  0.]]
```

> **Action**: Selected entering edge (row 3, col 1) with reduced cost -1.00
> **Action**: Augmented path found! Adjusted V by 1.00
**New Assignment X**:
```
[[1 0 0 0]
 [0 0 1 0]
 [0 0 0 1]
 [0 1 0 0]]
```

#### Iteration 2
**Status**: Searching for entering edge...
**Current Assignment X**:
```
[[1 0 0 0]
 [0 0 1 0]
 [0 0 0 1]
 [0 1 0 0]]
```

**Reduced Costs B**:
```
[[0. 1. 1. 2.]
 [0. 3. 0. 0.]
 [0. 5. 3. 0.]
 [1. 0. 3. 0.]]
```

#### Termination
> **Result**: No negative reduced costs found. Optimal solution reached.
**Final Assignment X**:
```
[[1 0 0 0]
 [0 0 1 0]
 [0 0 0 1]
 [0 1 0 0]]
```

**Total Cost**: 13.0
