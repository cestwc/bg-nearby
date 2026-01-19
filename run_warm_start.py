import torch
import numpy as np
from solver_tracking import solve

def format_matrix(M, name):
    s = f"**{name}**:\n```\n"
    if isinstance(M, torch.Tensor):
        M = M.detach().cpu().numpy()
    
    if M.ndim == 1:
        s += np.array2string(M, precision=2, separator=' ', suppress_small=True)
    else:
        s += np.array2string(M, precision=2, separator=' ', suppress_small=True)
    s += "\n```\n"
    return s

def run_trace():
    # C from example 1
    C = torch.tensor([
        [2, 3, 1, 1],
        [5, 8, 3, 2],
        [4, 9, 5, 1],
        [8, 7, 8, 4]
    ], dtype=torch.float64)

    # Warm start X
    X = torch.tensor([
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [1, 0, 0, 0],
        [0, 0, 0, 1]
    ], dtype=torch.long) # make sure it is long for indexing/one-hot

    # Warm start U
    U = torch.tensor([0, 3, 2, 5], dtype=torch.float64)

    # V will be derived by the solver from X and C,U
    
    print("## Solved with Warm Start\n")
    print(format_matrix(C, "Cost Matrix C"))
    print(format_matrix(X, "Warm Start X"))
    print(format_matrix(U, "Warm Start U"))

    # We pass V=None, the solver will compute V based on complementary slackness on X
    X_final, U_final, V_final, hist = solve(C, X=X, U=U, V=None, track=True)

    print("### Execution History (Warm Start)\n")
    
    step_count = 0
    for i, snapshot in enumerate(hist):
        tag = snapshot['tag']
        
        if tag.startswith("iter_start"):
            step_count += 1
            print(f"#### Iteration {step_count}")
            print(f"**Status**: Searching for entering edge...")
            print(format_matrix(snapshot['X'], "Current Assignment X"))
            print(format_matrix(snapshot['B'], "Reduced Costs B"))
            
        elif tag == "enter_kl":
            k, l = snapshot['k'], snapshot['l']
            val = snapshot['B'][k,l].item()
            print(f"> **Action**: Selected entering edge (row {k}, col {l}) with reduced cost {val:.2f}")
            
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
            print("#### Termination")
            print("> **Result**: No negative reduced costs found. Optimal solution reached.")
            print(format_matrix(snapshot['X'], "Final Assignment X"))
            
            cost = (C * snapshot['X']).sum().item()
            print(f"**Total Cost**: {cost}")

if __name__ == "__main__":
    run_trace()
