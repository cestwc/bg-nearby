import cvxpy as cp
import numpy as np

def solve_inverse_assignment(C_target, X_star, norm='L2', verbose=False):
    """
    Solves the inverse assignment problem.
    Finds a cost matrix C close to C_target such that X_star is optimal for C.
    
    Args:
        C_target: (n, n) numpy array, target cost matrix.
        X_star: (n, n) numpy array, 0/1 permutation matrix representing the optimal assignment.
        norm: str, 'L2', 'L1', or 'Linf'.
        verbose: bool, whether to print solver status.
        
    Returns:
        C_opt: (n, n) numpy array, the optimized cost matrix.
        status: str, solver status.
    """
    n = C_target.shape[0]
    
    # Indices for matched (M) and non-matched (NM) edges
    # X_star is 0/1, so we can use it as a mask or get indices
    rows_star, cols_star = np.where(X_star == 1)
    M = set(zip(rows_star, cols_star))
    
    # Decision variables
    u = cp.Variable(n, name='u')
    v = cp.Variable(n, name='v')
    C = cp.Variable((n, n), name='C')
    
    constraints = []
    
    eps = 1e-5 # For strict optimality if needed, though usually standard optimality is sufficient
    
    # Constraints:
    # u[i] + v[j] <= C[i, j] for all i, j (dual feasibility)
    # u[i] + v[j] == C[i, j] for all (i, j) in M (complementary slackness)
    
    # We can write this as:
    # C[i, j] >= u[i] + v[j] for all i, j
    # C[i, j] == u[i] + v[j] for (i, j) in M
    
    # However, to be efficient, we can iterate:
    for i in range(n):
        for j in range(n):
            if (i, j) in M:
                constraints.append(C[i, j] == u[i] + v[j])
            else:
                constraints.append(C[i, j] >= u[i] + v[j])
    
    # Objective function
    if norm == 'L2':
        objective = cp.Minimize(cp.sum_squares(C - C_target))
        problem = cp.Problem(objective, constraints)
        problem.solve(solver=cp.OSQP, verbose=verbose) # OSQP is good for QP
        
    elif norm == 'L1':
        # Minimize sum |C - C_target|
        # Helper vars D_pos, D_neg
        D_pos = cp.Variable((n, n), nonneg=True)
        D_neg = cp.Variable((n, n), nonneg=True)
        
        constraints_L1 = constraints + [
            C - C_target == D_pos - D_neg
        ]
        objective = cp.Minimize(cp.sum(D_pos + D_neg))
        problem = cp.Problem(objective, constraints_L1)
        problem.solve(solver=cp.CLARABEL, verbose=verbose) # CLARABEL or HiGHS or ECOS usually available
        
    elif norm == 'Linf':
        # Minimize max |C - C_target|
        epsilon = cp.Variable(nonneg=True)
        
        constraints_Linf = constraints + [
            C - C_target <= epsilon,
            C_target - C <= epsilon
        ]
        objective = cp.Minimize(epsilon)
        problem = cp.Problem(objective, constraints_Linf)
        problem.solve(solver=cp.CLARABEL, verbose=verbose)
        
    else:
        raise ValueError(f"Unknown norm: {norm}")
        
    if problem.status not in ["optimal", "optimal_inaccurate"]:
        print(f"Warning: Problem status is {problem.status}")
        return None, problem.status

    return C.value, problem.status
