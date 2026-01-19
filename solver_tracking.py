import torch

def _snapshot(history, tag, X, U, V, B=None, k=None, l=None, R=None, Q=None, epsilon=None):
    history.append({
        "tag": tag,
        "X": X.detach().clone(),
        "U": U.detach().clone(),
        "V": V.detach().clone(),
        "B": None if B is None else B.detach().clone(),
        "k": k, "l": l,
        "R": None if R is None else list(R),
        "Q": None if Q is None else list(Q),
        "epsilon": None if epsilon is None else float(epsilon),
    })

def solve_1bc(n, X, k, l, B, R, Q, tol=1e-9):
    """
    One pass of label propagation.
    - Q[j] = i  means column j labeled by row i
    - R[i] = j  means row i labeled by column j (the matched column for i)
    """
    changed = False

    # If a column j is labeled, then the matched row i = argmax X[:,j] becomes labeled (R[i]=j)
    for j in range(n):
        if Q[j] is not None:
            i = int(X[:, j].argmax().item())
            if R[i] != j:
                R[i] = j
                changed = True

    # From labeled rows, label new columns via equality edges (B==0) that are not yet labeled
    for i in range(n):
        # NOTE: your original skipped i==k; I keep that behavior as an option.
        # If you want the "safer" variant, remove the `if i == k: continue`.
        if i == k:
            continue

        if R[i] is not None:
            for j in range(n):
                if Q[j] is None and abs(float(B[i, j])) <= tol:
                    Q[j] = i
                    changed = True

    return R, Q, changed

def solve_from_kl(n, C, X, k, l, U, V, B, history=None, tol=1e-9):
    R = [None] * n
    Q = [None] * n

    # Initialize: label column l by row k
    Q[l] = k

    if history is not None:
        _snapshot(history, tag="enter_kl", X=X, U=U, V=V, B=B, k=k, l=l, R=R, Q=Q)

    # Propagate labels until no change
    while True:
        R, Q, changed = solve_1bc(n, X, k, l, B, R, Q, tol=tol)
        if not changed:
            break

    if history is not None:
        _snapshot(history, tag="after_labeling", X=X, U=U, V=V, B=B, k=k, l=l, R=R, Q=Q)

    # Case 1: found a cycle reaching row k via some matched edge (R[k] != None and not the start column)
    if R[k] is not None and R[k] != l:
        k_ = k
        l_ = l

        # Augment along the implied alternating cycle
        while True:
            X[k_, l_] = 1
            l_ = R[k_]
            X[k_, l_] = 0
            k_ = Q[l_]
            if k_ == k and l_ == l:
                break

        # Make the entering edge (k,l) tight by adjusting V[l]
        epsilon = -B[k, l]
        V[l] = V[l] - epsilon
        B = C - U.unsqueeze(1) - V

        if history is not None:
            _snapshot(history, tag="after_augment", X=X, U=U, V=V, B=B, k=None, l=None, epsilon=epsilon)

        return X, None, None, U, V, B

    # Case 2: dual update
    # epsilon = min_{i labeled row, j unlabeled col} B[i,j] among B>=0 entries
    J = (B >= -tol)
    for i in range(n):
        for j in range(n):
            J[i, j] = bool(J[i, j]) and (R[i] is not None) and (Q[j] is None)

    if J.any():
        epsilon = B[J].min()
    else:
        # fallback (matches your original)
        epsilon = -B[k, l]

    # Update U on labeled rows, V on labeled cols
    for i in range(n):
        if R[i] is not None:
            U[i] = U[i] + epsilon

    for j in range(n):
        if Q[j] is not None:
            V[j] = V[j] - epsilon

    B = C - U.unsqueeze(1) - V

    if history is not None:
        _snapshot(history, tag="after_dual_update", X=X, U=U, V=V, B=B, k=k, l=l, R=R, Q=Q, epsilon=epsilon)

    # pick next negative reduced-cost entry if any
    if B[k, l].item() < -tol:
        return X, k, l, U, V, B
    else:
        for i in range(n):
            for j in range(n):
                if B[i, j].item() < -tol:
                    return X, i, j, U, V, B

        # No negative entries => optimal
        return X, None, None, U, V, None

def solve(C, X=None, U=None, V=None, tol=1e-9, track=False):
    """
    Returns:
      (X, U, V) if track=False
      (X, U, V, history) if track=True
    """
    n = C.shape[0]
    history = [] if track else None

    if X is None:
        X = torch.diag(torch.ones(n, dtype=torch.long, device=C.device))
        U = torch.zeros(n, dtype=C.dtype, device=C.device)
        V = torch.zeros(n, dtype=C.dtype, device=C.device)

    if U is None:
        U = torch.zeros(n, dtype=C.dtype, device=C.device)
    if V is None:
        V = torch.zeros(n, dtype=C.dtype, device=C.device)

    # Initialize V to satisfy complementary slackness on X (same as your code)
    V = ((C - U.unsqueeze(1)) * X.to(C.dtype)).sum(0)
    B = C - U.unsqueeze(1) - V

    # Choose entering edge: most negative reduced cost
    idx = int(B.argmin().item())
    k, l = divmod(idx, n)

    step = 0
    while True:
        if track:
            _snapshot(history, tag=f"iter_start_{step}", X=X, U=U, V=V, B=B, k=k, l=l)

        # If no negative reduced cost, optimal
        if B[k, l].item() >= -tol:
            if track:
                _snapshot(history, tag="optimal", X=X, U=U, V=V, B=B)
            return (X, U, V, history) if track else (X, U, V)

        X, k_new, l_new, U, V, B_new = solve_from_kl(n, C, X, k, l, U, V, B, history=history, tol=tol)
        step += 1

        if B_new is None:
            # optimal
            if track:
                _snapshot(history, tag="optimal", X=X, U=U, V=V, B=B)
            return (X, U, V, history) if track else (X, U, V)

        # continue with next entering edge
        k, l, B = k_new, l_new, B_new

        if k is None:
             idx = int(B.argmin().item())
             k, l = divmod(idx, n)

