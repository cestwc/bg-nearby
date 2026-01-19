import torch
import numpy as np
from solver_tracking import solve
from inverse_assignment import solve_inverse_assignment

def format_matrix(M, name):
    s = f"**{name}**:\n```\n"
    if isinstance(M, torch.Tensor):
        M = M.detach().cpu().numpy()
    if isinstance(M, list): # For R, Q vectors
         s += str(M)
    else:
        s += np.array2string(M, precision=2, separator=' ', suppress_small=True)
    s += "\n```\n"
    return s

def run_experiment():
    # 1. Define C_target (C')
    C_target = torch.tensor([
        [2, 3, 1, 1],
        [5, 8, 3, 2],
        [4, 9, 5, 1],
        [8, 7, 8, 4]
    ], dtype=torch.float64)

    print("# Suboptimal Inverse Experiment\n")
    print("## 1. Initial Solve of C'\n")
    print(format_matrix(C_target, "Target Cost Matrix C'"))

    X_final, _, _, hist = solve(C_target, track=True)
    
    # Identify the optimal X (last state)
    # The history has 'optimal' tag at the end.
    # The snapshots are taken at start of iter, and after various internal steps.
    # We want X from the "second-last step".
    # Let's count iterations.
    
    iterations = [s for s in hist if s['tag'].startswith('iter_start')]
    n_iters = len(iterations)
    print(f"Total iterations to solve C': {n_iters}")
    
    # We want X' from the second-to-last iteration (e.g., if 8 iters, take iter 7)
    # Note: `iterations` list is 0-indexed, so it contains iter_start_0 to iter_start_7
    # iter_start_7 gave the optimal solution (verified in previous trace).
    # So we want iter_start_6.
    
    target_iter_idx = n_iters - 2
    snapshot_suboptimal = iterations[target_iter_idx]
    
    X_prime = snapshot_suboptimal['X']
    
    print(f"Selected X' from Iteration {target_iter_idx + 1} (Suboptimal):")
    print(format_matrix(X_prime, "Suboptimal Assignment X'"))
    
    # Confirm it is different from optimal
    if torch.all(X_prime == X_final):
        print("WARNING: X' is identical to optimal X. Picking an earlier one.")
        target_iter_idx = n_iters - 3
        snapshot_suboptimal = iterations[target_iter_idx]
        X_prime = snapshot_suboptimal['X']
        print(f"Re-selected X' from Iteration {target_iter_idx + 1}:")
        print(format_matrix(X_prime, "Suboptimal Assignment X'"))

    # 2. Inverse Assignment
    print("\n## 2. Inverse Optimization\n")
    print(f"Finding new cost matrix C such that X' is optimal, close to C'.")
    
    # helper needs numpy
    C_target_np = C_target.cpu().numpy()
    X_prime_np = X_prime.cpu().numpy()
    
    # Use L2 norm
    C_new_np, status = solve_inverse_assignment(C_target_np, X_prime_np, norm='L2')
    
    if C_new_np is None:
        print(f"Inverse solver failed: {status}")
        return

    print(format_matrix(C_new_np, "Recovered Cost Matrix C"))
    print(f"**Solver Status**: {status}")

    # 3. Re-solve C
    print("\n## 3. Re-Solving with Recovered C\n")
    C_new = torch.tensor(C_new_np, dtype=torch.float64)
    
    X_new, U_new, V_new, hist_new = solve(C_new, track=True)
    
    print("### Execution History (Re-Solve)\n")
    
    step_count = 0
    for i, snapshot in enumerate(hist_new):
        tag = snapshot['tag']
        
        if tag.startswith("iter_start"):
            step_count += 1
            print(f"#### Iteration {step_count}")
            # print(f"Status: Searching for entering edge...")
            print(format_matrix(snapshot['X'], "Assignment X"))
            # print(format_matrix(snapshot['B'], "Reduced Costs B"))
            
        elif tag == "enter_kl":
            k, l = snapshot['k'], snapshot['l']
            val = snapshot['B'][k,l].item()
            print(f"> **Action**: Selected entering edge ({k}, {l}), reduced cost {val:.2f}")
            
        elif tag == "after_augment":
            eps = snapshot['epsilon']
            print(f"> **Action**: Augmented path found! dV = {eps:.2f}")
        
        elif tag == "after_dual_update":
            eps = snapshot['epsilon']
            print(f"> **Action**: Dual update, epsilon = {eps:.2f}")
            
        elif tag == "optimal":
            print("#### Termination")
            print("> **Result**: Optimal solution reached.")
            print(format_matrix(snapshot['X'], "Final Assignment X"))
            
            # Check if this matches X_prime
            is_match = torch.all(snapshot['X'] == X_prime)
            print(f"**Matches X'?**: {is_match}")
            
            cost = (C_new * snapshot['X']).sum().item()
            cost_prime = (C_new * X_prime).sum().item()
            print(f"**Total Cost**: {cost:.4f}")
            print(f"**Cost of X'**: {cost_prime:.4f}")

if __name__ == "__main__":
    run_experiment()
