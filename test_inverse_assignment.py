import numpy as np
import time
from scipy.optimize import linear_sum_assignment
from inverse_assignment import solve_inverse_assignment
import pandas as pd

def generate_problem(n):
    """Generates a random problem instance."""
    # Create a random target cost matrix
    C_target = np.random.rand(n, n)
    
    # Define an arbitrary assignment as X_star (e.g., diagonal)
    # Or optimize C_target to get a "natural" X_star, then perturn C_target?
    # The prompt implies we are given an X_star that we WANT to be optimal.
    # It doesn't have to be optimal for C_target initially.
    
    # Let's pick a random permutation for X_star
    p = np.random.permutation(n)
    X_star = np.zeros((n, n))
    for r, c in enumerate(p):
        X_star[r, c] = 1
        
    return C_target, X_star, p

def verify_optimality(C, X_star_indices):
    """
    Checks if the assignment defined by X_star_indices is optimal for cost matrix C.
    Uses linear_sum_assignment to find the optimal assignment for C.
    Note: Optimality might not be unique. This check verifies if the *cost* is minimal.
    Ideally we want X_star to be ONE of the optimal solutions.
    """
    row_ind, col_ind = linear_sum_assignment(C)
    min_cost = C[row_ind, col_ind].sum()
    
    target_cost = 0
    matches = True
    
    # X_star_indices is a list/array of column indices where row i is matched to col X_star_indices[i]
    # actually let's reconstruct it.
    # passed X_star permutation array p from generate_problem
    
    rows = np.arange(len(X_star_indices))
    cols = X_star_indices
    target_cost = C[rows, cols].sum()
    
    # Allow small float error
    is_optimal = np.isclose(target_cost, min_cost, atol=1e-5)
    
    return is_optimal, target_cost, min_cost

def run_tests():
    sizes = [5, 10, 20, 50]
    norms = ['L2', 'L1', 'Linf']
    
    results = []
    
    print(f"{'Size':<5} | {'Norm':<5} | {'Status':<10} | {'Time (s)':<8} | {'Opt Check':<10} | {'Dist':<10}")
    print("-" * 65)
    
    for n in sizes:
        C_target, X_star, X_star_p = generate_problem(n)
        
        # Capture example matrices for the first size (n=5) to include in documentation
        if n == 5:
            print(f"\n--- Example Matrices (Size {n}) ---")
            print(f"Target Assignment X_star (Indices): {X_star_p}")
            print("Target Cost Matrix C_target:")
            print(np.array2string(C_target, precision=3, suppress_small=True))
        
        for norm in norms:
            start_time = time.time()
            try:
                C_opt, status = solve_inverse_assignment(C_target, X_star, norm=norm)
                elapsed = time.time() - start_time
                
                if C_opt is None:
                    print(f"{n:<5} | {norm:<5} | {status:<10} | {elapsed:<8.4f} | {'N/A':<10} | {'N/A':<10}")
                    results.append({
                        'Size': n, 'Norm': norm, 'Status': status, 'Time': elapsed, 
                        'Optimal': False, 'Distance': np.nan
                    })
                    continue
                
                # Verify optimality
                is_optimal, cost_star, cost_solver = verify_optimality(C_opt, X_star_p)
                
                # Calculate distance
                if norm == 'L2':
                    dist = np.sqrt(np.sum((C_opt - C_target)**2))
                elif norm == 'L1':
                    dist = np.sum(np.abs(C_opt - C_target))
                elif norm == 'Linf':
                    dist = np.max(np.abs(C_opt - C_target))
                
                print(f"{n:<5} | {norm:<5} | {status:<10} | {elapsed:<8.4f} | {str(is_optimal):<10} | {dist:<10.4f}")
                
                if n == 5:
                    print(f"\nrecovered C ({norm}):")
                    print(np.array2string(C_opt, precision=3, suppress_small=True))
                    # Check X_star cost vs optimal cost explicitly here for display maybe?
                    # print(f"Optimality Gap: {abs(cost_star - cost_solver):.2e}")
                
                results.append({
                    'Size': n, 'Norm': norm, 'Status': status, 'Time': elapsed, 
                    'Optimal': is_optimal, 'Distance': dist
                })
                
            except Exception as e:
                print(f"{n:<5} | {norm:<5} | ERROR: {e}")
                import traceback
                traceback.print_exc()
                
    # Save results summary
    df = pd.DataFrame(results)
    df.to_csv('dynamic/inverse/results.csv', index=False)
    print("\nResults saved to dynamic/inverse/results.csv")

if __name__ == "__main__":
    run_tests()
