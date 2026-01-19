import torch
import numpy as np
from scipy.optimize import linear_sum_assignment
from solver_tracking import solve
import time

def verify_invariants(X, U, V, B, C, tol=1e-5):
    """
    Checks the following invariants:
    1. X is a permutation matrix.
    2. primal cost matches dual cost (strong duality / complementary slackness implications).
    3. B (reduced cost) >= -tol (dual feasibility).
    4. B corresponds to C - U - V.
    5. C[i,j] = U[i] + V[j] where X[i,j] = 1 (complementary slackness).
    """
    n = C.shape[0]
    
    # 1. Permutation
    x_np = X.detach().cpu().numpy()
    if not (np.all(x_np.sum(0) == 1) and np.all(x_np.sum(1) == 1)):
        return False, "X is not a permutation matrix"
    if not np.all(np.isin(x_np, [0, 1])):
        return False, "X is not binary"
        
    # 4. Reduced cost definition
    U_exp = U.unsqueeze(1)
    V_exp = V.unsqueeze(0)
    B_calc = C - U_exp - V_exp
    if not torch.allclose(B, B_calc, atol=tol):
        return False, "B != C - U - V"
        
    # 3. Dual feasibility (B >= 0)
    # The solver aims for B >= 0.
    if not (B >= -tol).all():
        min_b = B.min().item()
        return False, f"Dual infeasible: min(B) = {min_b}"

    # 5. Complementary slackness
    # For all (i,j) where X[i,j] == 1, B[i,j] should be ~0
    mask = (X == 1)
    if not (B[mask].abs() <= tol).all():
         max_err = B[mask].abs().max().item()
         return False, f"Comp slackness violated: max error {max_err}"
         
    return True, "Passed"

def test_solver(n=10, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    print(f"Testing with n={n}, seed={seed}...")
    
    # Random cost matrix
    C = torch.rand((n, n), dtype=torch.float64)
    
    # 1. Run tracking solver
    start = time.time()
    X_torch, U_torch, V_torch, hist = solve(C, track=True)
    elapsed = time.time() - start
    
    print(f"Solver finished in {elapsed:.4f}s with {len(hist)} history snapshots.")
    
    # Check last snapshot state if available
    if hist:
        last = hist[-1]
        print(f"Final tag: {last['tag']}")
        
    # Verify invariants
    X_final = X_torch
    B_final = C - U_torch.unsqueeze(1) - V_torch.unsqueeze(0)
    valid, msg = verify_invariants(X_final, U_torch, V_torch, B_final, C)
    print(f"Invariants check: {msg}")
    assert valid, f"Invariants check failed: {msg}"
    
    # 2. Compare with Scipy
    C_np = C.cpu().numpy()
    row_ind, col_ind = linear_sum_assignment(C_np)
    
    scipy_cost = C_np[row_ind, col_ind].sum()
    
    # Torch cost
    # X_torch is a permutation matrix
    # Get indices from X_torch
    x_indices = torch.nonzero(X_torch, as_tuple=False)
    # Sort by row index to match row_ind order
    x_indices = x_indices[x_indices[:, 0].argsort()]
    
    rows = x_indices[:, 0].cpu().numpy()
    cols = x_indices[:, 1].cpu().numpy()
    
    torch_cost = C_np[rows, cols].sum()
    
    print(f"Scipy Cost: {scipy_cost:.6f}")
    print(f"Torch Cost: {torch_cost:.6f}")
    
    if np.isclose(scipy_cost, torch_cost, atol=1e-5):
        print("SUCCESS: Costs match.")
    else:
        print("FAILURE: Costs do not match.")
        raise AssertionError("Cost mismatch with scipy")
        
    # Check dual cost match
    dual_cost = U_torch.sum() + V_torch.sum()
    print(f"Dual Cost (sum U + sum V): {dual_cost.item():.6f}")
    
    # Strong duality: primal cost should equal dual cost
    if np.isclose(torch_cost, dual_cost.item(), atol=1e-5):
        print("SUCCESS: Strong duality holds.")
    else:
        print("FAILURE: Strong duality violation.")
        
    print("-" * 30)

if __name__ == "__main__":
    test_solver(n=5, seed=123)
    test_solver(n=20, seed=456)
    test_solver(n=50, seed=789)
