"""
PBEM: Probability-Based Equilibrium Model of spatial accessibility.

Reference implementation of the model described in
Brooks N, Tagar Z. "A probability-based equilibrium model of spatial accessibility
to healthcare: application to emergency departments in Israel" (Appendices A-D).

Inputs
    D : (n,)   demand (population) of each locality
    S : (m,)   capacity of each facility (facilities with zero capacity should be removed)
    C : (n, m) travel cost from each locality to each facility

Planner-set parameters
    h     : travel horizon, share of overall capacity within each locality's decay slope (0 < h < 1)
    w_max : distance-decay weight of the nearest facility (0.5 < w_max < 1)
    L     : relative load tolerance (L > 1)

Derived quantities
    alpha  = ln(w_max / w_min) / ln(L),  w_min = 1 - w_max      (Appendix C)
    lambda = 2 / (2 + alpha)                                     (Appendix D.4)

Requires numpy only.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class PBEMResult:
    Q: np.ndarray            # (m,) equilibrium demand allocated to each facility
    P: np.ndarray            # (n, m) probability that a resident of locality i uses facility j
    SDR: np.ndarray          # (n,) supply-demand ratio of each locality (capacity per resident)
    TC: np.ndarray           # (n,) travel cost (TC) of each locality: sum_j P_ij * c_ij
    W: np.ndarray            # (n, m) distance-decay weights
    theta: np.ndarray        # (n,) log-logistic scale per locality
    gamma: np.ndarray        # (n,) log-logistic shape per locality
    horizon_rank: np.ndarray # (n,) rank of each locality's horizon facility
    alpha: float
    lam: float
    iterations: int          # number of damped updates until the largest change fell below eps
    max_change: list         # largest change in Q at each update
    Q_path: np.ndarray       # (iterations + 1, m) Q at each iteration, starting from Q0

    def relative_load(self, S):
        """Allocated demand per unit of capacity, relative to the overall average (Methods, Facility measures)."""
        return (self.Q / S) / (self.Q.sum() / S.sum())


def distance_decay(C, S, h=0.2, w_max=0.99, min_cost=0.5):
    """Locality-specific log-logistic distance decay (Appendix B)."""
    C = np.maximum(np.asarray(C, float), min_cost)           # B.4: costs below min_cost are set to min_cost
    S = np.asarray(S, float)
    n, m = C.shape
    w_min = 1.0 - w_max
    order = np.argsort(C, axis=1, kind='stable')             # facilities in ascending travel cost
    cum = np.cumsum(S[order], axis=1)                        # cumulative capacity by rank
    hz = np.argmax(cum >= h * S.sum(), axis=1) + 1           # B.1: first rank reaching h of overall capacity
    hz = np.maximum(hz, 2)                                   # if the nearest facility alone exceeds it, use rank 2
    rows = np.arange(n)
    d1 = C[rows, order[:, 0]]
    dh = C[rows, order[rows, hz - 1]]
    dh = np.where(dh > d1, dh, 1.01 * d1)                    # B.4: tied anchor distances
    gamma = 2.0 * np.log(w_max / w_min) / np.log(dh / d1)      # B.2: shape
    theta = np.sqrt(d1 * dh)                                 # B.2: scale (geometric mean of the anchors)
    with np.errstate(over='ignore'):
        W = 1.0 / (1.0 + (C / theta[:, None]) ** gamma[:, None])
    return W, theta, gamma, hz


def run_pbem(D, S, C, h=0.2, w_max=0.99, L=4.0, eps=1.0, max_iter=200, min_cost=0.5, weights=None):
    """Solve the PBEM equilibrium by damped fixed-point iteration (Appendix A).

    weights: optional (W, theta, gamma, horizon_rank) from an earlier run, e.g. to keep the
    baseline distance-decay weights in a capacity scenario. If None, they are computed from C and S.
    """
    D, S, C = np.asarray(D, float), np.asarray(S, float), np.asarray(C, float)
    if not (0 < h < 1 and 0.5 < w_max < 1 and L > 1):
        raise ValueError('Require 0 < h < 1, 0.5 < w_max < 1 and L > 1.')
    W, theta, gamma, hz = distance_decay(C, S, h, w_max, min_cost) if weights is None else weights
    alpha = np.log(w_max / (1.0 - w_max)) / np.log(L)
    lam = 2.0 / (2.0 + alpha)

    def probabilities(Q):
        R = S / Q
        H = (R / R.max()) ** alpha * W                       # Huff index H_ij = R~_j^alpha * w_ij, R~_j = R_j / max R
        return H / H.sum(axis=1, keepdims=True)

    Q = D.sum() * S / S.sum()                                # Q0: demand in proportion to capacity
    path, changes = [Q.copy()], []
    for _ in range(max_iter):
        Q_new = (1 - lam) * Q + lam * (D[:, None] * probabilities(Q)).sum(axis=0)
        changes.append(float(np.abs(Q_new - Q).max()))
        Q = Q_new
        path.append(Q.copy())
        if changes[-1] < eps:
            break
    else:
        raise RuntimeError(f'No convergence within {max_iter} iterations (last change {changes[-1]:.3g}).')

    P = probabilities(Q)
    alloc = D[:, None] * P                                   # demand from locality i at facility j
    supply = alloc / alloc.sum(axis=0) * S                   # S_ij = S_j * share of j's demand from i
    SDR = supply.sum(axis=1) / D
    TC = (P * C).sum(axis=1)
    return PBEMResult(Q=alloc.sum(axis=0), P=P, SDR=SDR, TC=TC, W=W, theta=theta, gamma=gamma,
                      horizon_rank=hz, alpha=float(alpha), lam=float(lam), iterations=len(changes),
                      max_change=changes, Q_path=np.array(path))


if __name__ == '__main__':
    # Small synthetic example: 6 localities, 3 facilities
    rng = np.random.default_rng(0)
    D = rng.integers(1_000, 50_000, 6).astype(float)
    S = np.array([10.0, 25.0, 5.0])
    C = rng.uniform(2, 60, (6, 3))
    r = run_pbem(D, S, C, h=0.3, w_max=0.99, L=4)
    print(f'alpha = {r.alpha:.2f}, lambda = {r.lam:.2f}, converged after {r.iterations} iterations')
    print('Allocated demand Q:', np.round(r.Q))
    print('SDR per 10,000:', np.round(1e4 * r.SDR, 2))
    print('TC:', np.round(r.TC, 1))
