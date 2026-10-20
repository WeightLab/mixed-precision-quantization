"""Low-rank fp16 adapters that correct the quantization error of one matrix (the static form of "add information
from the high-precision model to the low-precision one").

For a weight W [out, in] and its RTN dequantization Q, the error E = W - Q is approximated by A @ B with A [out, r],
B [r, in], minimising the activation-weighted error tr((E - AB) H (E - AB)^T), where H = X^T X / n is the input-side
Hessian of the matrix on a calibration set (``mpq.proxies``). With H = L L^T (Cholesky, after the usual 1% diagonal
damping), the minimiser is the rank-r truncation of the SVD of E L: A B = U_r S_r V_r^T L^{-1} (Eckart-Young on the
transformed error). ``H = I`` gives the data-free SVD of E. ``alternate`` re-quantizes W - AB and refits (LoftQ-style).

A and B are stored as fp16 (``round_fp16``), balanced as A = U_r sqrt(S_r), B = sqrt(S_r) V_r^T L^{-1}; the evaluated
matrix is Q + fp32(A16) @ fp32(B16). Storage charged for an adapter: 16 (out + in) r bits.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg

from mpq import quant


@dataclass
class Fit:
    A: np.ndarray  # [out, r_max] fp32, balanced
    B: np.ndarray  # [r_max, in] fp32, balanced
    singular: np.ndarray  # S of E L, all min(out, in) values (fp64)
    total_weighted_error: float  # tr(E H' E^T) = sum S^2
    damp: float

    def truncate(self, r: int) -> tuple[np.ndarray, np.ndarray]:
        if r > self.A.shape[1]:
            raise ValueError(f"rank {r} > fitted {self.A.shape[1]}")
        return self.A[:, :r], self.B[:r]

    def captured_fraction(self, r: int) -> float:
        """Share of the weighted error removed by the rank-r adapter (before fp16 rounding)."""
        s2 = self.singular**2
        return float(s2[:r].sum() / s2.sum()) if s2.sum() > 0 else 0.0


def damped_cholesky(H: np.ndarray, percdamp: float = 0.01) -> tuple[np.ndarray, float]:
    """Lower Cholesky factor of H + damp I, damp = percdamp * mean(diag H) (GPTQ's damping)."""
    H = np.asarray(H, np.float64)
    damp = percdamp * float(np.mean(np.diag(H)))
    L = linalg.cholesky(H + damp * np.eye(H.shape[0]), lower=True)
    return L, damp


def fit(E: np.ndarray, H: np.ndarray | None, r_max: int, percdamp: float = 0.01) -> Fit:
    """Weighted low-rank fit of the error E [out, in]; H None = identity (plain SVD)."""
    E = np.asarray(E, np.float64)
    if H is None:
        L, damp = None, 0.0
        M = E
    else:
        L, damp = damped_cholesky(H, percdamp)
        M = E @ L
    U, S, Vt = linalg.svd(M, full_matrices=False, lapack_driver="gesdd")
    r = min(r_max, S.size)
    sq = np.sqrt(S[:r])
    A = U[:, :r] * sq
    Bt = Vt[:r].T * sq  # [in, r] = V_r sqrt(S_r)
    if L is not None:
        # B = sqrt(S) V^T L^{-1}  <=>  B^T = L^{-T} V sqrt(S)  <=>  solve L^T B^T = V sqrt(S)
        Bt = linalg.solve_triangular(L.T, Bt, lower=False)
    return Fit(
        A.astype(np.float32), Bt.T.astype(np.float32), S, float((S**2).sum()), damp
    )


def round_fp16(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(A, np.float32).astype(np.float16)
    b = np.asarray(B, np.float32).astype(np.float16)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise OverflowError("adapter does not fit fp16")
    return a, b


def apply(Q: np.ndarray, A16: np.ndarray, B16: np.ndarray) -> np.ndarray:
    """Q + fp32(A16) @ fp32(B16), fp32."""
    return (
        np.asarray(Q, np.float32) + A16.astype(np.float32) @ B16.astype(np.float32)
    ).astype(np.float32)


def weighted_error(D: np.ndarray, H: np.ndarray | None) -> float:
    """tr(D H D^T) (H None = ||D||_F^2), fp64."""
    D = np.asarray(D, np.float64)
    if H is None:
        return float((D * D).sum())
    return float(np.einsum("ij,jk,ik->", D, np.asarray(H, np.float64), D))


def adapter_bits(shape, r: int) -> int:
    out_f, in_f = shape
    return 16 * r * (out_f + in_f)


def fit_rtn(
    W: np.ndarray,
    bits: int,
    H: np.ndarray | None,
    r_max: int,
    group: int = 128,
    alternate: int = 0,
):
    """RTN quantize W, fit the adapter on the error. ``alternate`` > 0: that many extra rounds of
    Q = rtn(W - A16 B16) and refit of W - Q at rank r_max (the result is then specific to r_max).
    Returns (Q, Fit, A16, B16)."""
    W = np.asarray(W, np.float32)
    Q = quant.rtn(W, bits, group)
    f = fit(W - Q, H, r_max)
    A16, B16 = round_fp16(*f.truncate(r_max))
    for _ in range(alternate):
        Q = quant.rtn(W - A16.astype(np.float32) @ B16.astype(np.float32), bits, group)
        f = fit(W - Q, H, r_max)
        A16, B16 = round_fp16(*f.truncate(r_max))
    return Q, f, A16, B16
