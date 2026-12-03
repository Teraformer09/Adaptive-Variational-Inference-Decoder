"""Reliability-guided bounded OSD-0 correction for d=5."""

import numpy as np


def bounded_osd0(H, syndrome, posterior):
    H = np.asarray(H, dtype=np.uint8) & 1
    syndrome = np.asarray(syndrome, dtype=np.uint8).flatten() & 1
    llr = np.asarray(posterior, dtype=np.float64).flatten()

    m, n = H.shape
    if syndrome.size != m or llr.size != n:
        raise ValueError("H, syndrome and posterior dimensions do not match")

    hard = (llr < 0).astype(np.uint8)
    residual = syndrome ^ ((H @ hard) & 1)

    def rank_gf2(A):
        A = A.copy() & 1
        r = 0
        for c in range(A.shape[1]):
            pivots = np.flatnonzero(A[r:, c])
            if not len(pivots):
                continue
            p = r + pivots[0]
            A[[r, p]] = A[[p, r]]
            for i in range(A.shape[0]):
                if i != r and A[i, c]:
                    A[i] ^= A[r]
            r += 1
            if r == A.shape[0]:
                break
        return r

    basis = []
    for q in np.argsort(-np.abs(llr)):
        trial = basis + [int(q)]
        if rank_gf2(H[:, trial]) > len(basis):
            basis.append(int(q))
        if len(basis) == m:
            break

    if len(basis) != m:
        raise ValueError("Parity-check matrix does not have full row rank")

    A = H[:, basis].copy()
    aug = np.column_stack((A, residual)).astype(np.uint8)

    for c in range(m):
        pivots = np.flatnonzero(aug[c:, c])
        if not len(pivots):
            raise ValueError("Selected OSD information set is singular")
        p = c + pivots[0]
        aug[[c, p]] = aug[[p, c]]
        for r in range(m):
            if r != c and aug[r, c]:
                aug[r] ^= aug[c]

    flips = aug[:, m]
    candidate = hard.copy()
    candidate[basis] ^= flips

    if not np.array_equal((H @ candidate) & 1, syndrome):
        raise RuntimeError("OSD-0 candidate failed syndrome verification")

    return candidate
