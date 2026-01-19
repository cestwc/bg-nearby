import torch
import numpy as np
from solver_tracking import solve

def format_matrix(M, name):
    s = f"**{name}**:\n```\n"
    if isinstance(M, torch.Tensor):
        M = M.detach().cpu().numpy()
    
    # Check if M is 1D or 2D
    if M.ndim == 1:
        # Format as row vector
        s += np.array2string(M, precision=2, separator=' ', suppress_small=True)
    else:
        s += np.array2string(M, precision=2, separator=' ', suppress_small=True)
    s += "\n```\n"
    return s

def run_trace():
    # Define the cost matrix from the user's example
    # 2 3 1 1
    # 5 8 3 2
    # 4 9 5 1
    # 8 7 8 4
    C = torch.tensor([
        [2, 3, 1, 1],
        [5, 8, 3, 2],
        [4, 9, 5, 1],
        [8, 7, 8, 4]
    ], dtype=torch.float64)

    print("# Iterative Solver Trace\n")
    print("## Problem Setup")
    print(format_matrix(C, "Cost Matrix C"))

    X, U, V, hist = solve(C, track=True)

    print("## Execution History\n")
    
    step_count = 0
    for i, snapshot in enumerate(hist):
        tag = snapshot['tag']
        
        # Filter for interesting events to avoid too much noise
        # We probably want to see state at start of significant updates
        if tag.startswith("iter_start"):
            step_count += 1
            print(f"### Iteration {step_count}")
            print(f"Status: Searching for entering edge...")
            # We can show the current state
            # but maybe only show it if something changed? 
            # Let's show X and Reduced Costs B
            print(format_matrix(snapshot['X'], "Current Assignment X"))
            print(format_matrix(snapshot['B'], "Reduced Costs B"))
            
        elif tag == "enter_kl":
            k, l = snapshot['k'], snapshot['l']
            print(f"> **Action**: Selected entering edge (row {k}, col {l}) with reduced cost {snapshot['B'][k,l]:.2f}")
            
        elif tag == "after_labeling":
            pass 
            # R = snapshot['R']
            # Q = snapshot['Q']
            # print(f"Labeling finished. R={R}, Q={Q}")
            
        elif tag == "after_augment":
            eps = snapshot['epsilon']
            print(f"> **Action**: Augmented path found! Adjusted V by {eps:.2f}")
            print(format_matrix(snapshot['X'], "New Assignment X"))
        
        elif tag == "after_dual_update":
            eps = snapshot['epsilon']
            print(f"> **Action**: No augmenting path. Dual update with epsilon = {eps:.2f}")
            print(format_matrix(snapshot['U'], "Updated U"))
            print(format_matrix(snapshot['V'], "Updated V"))
            
        elif tag == "optimal":
            print("### Termination")
            print("> **Result**: No negative reduced costs found. Optimal solution reached.")
            print(format_matrix(snapshot['X'], "Final Assignment X"))
            print(format_matrix(snapshot['U'], "Final Standard Potentials U"))
            print(format_matrix(snapshot['V'], "Final Standard Potentials V"))
            
            cost = (C * snapshot['X']).sum().item()
            print(f"**Total Cost**: {cost}")

if __name__ == "__main__":
    run_trace()
