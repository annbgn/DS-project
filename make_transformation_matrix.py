
import numpy as np


def find_transformation(S, D):
    """
    Find transformation matrix T such that:

        S @ T ~= D

    First attempts the normal-equation solution using
    Cholesky decomposition.

    Falls back to SVD-based least squares if Cholesky fails.

    Args:
        S: Spectrogram matrix, shape (n_samples, n_features).
        D: Target matrix, shape (n_samples, n_targets).

    Returns:
        T: Transformation matrix.
    """

    S = np.asarray(S, dtype=float)
    D = np.asarray(D, dtype=float)

    # Check dimensions
    if S.ndim != 2 or D.ndim != 2:
        raise ValueError("S and D must both be 2D matrices.")

    # Check number of observations
    if S.shape[0] != D.shape[0]:
        raise ValueError(
            f"Different number of rows: "
            f"S has {S.shape[0]}, D has {D.shape[0]}."
        )

    # Check empty matrices
    if S.size == 0 or D.size == 0:
        raise ValueError("Matrices cannot be empty.")

    # Check NaN and infinity
    if not np.isfinite(S).all():
        raise ValueError("S contains NaN or infinite values.")

    if not np.isfinite(D).all():
        raise ValueError("D contains NaN or infinite values.")

    print(f"S shape: {S.shape}")
    print(f"D shape: {D.shape}")

    # Calculate normal equations
    A = S.T @ S
    B = S.T @ D

    rank = np.linalg.matrix_rank(S)
    condition_number = np.linalg.cond(S)

    print(f"Rank of S: {rank}/{S.shape[1]}")
    print(f"Condition number of S: {condition_number:.4e}")

    # Try Cholesky decomposition
    try:
        L = np.linalg.cholesky(A)

        # Solve L @ Y = B
        Y = np.linalg.solve(L, B)

        # Solve L.T @ T = Y
        T = np.linalg.solve(L.T, Y)

        print("Solution obtained using Cholesky decomposition.")

    except np.linalg.LinAlgError:

        print("Cholesky failed. Falling back to SVD-based least squares.")

        T, residuals, rank, singular_values = np.linalg.lstsq(
            S,
            D,
            rcond=None
        )

        print("Solution obtained using SVD-based least squares.")

    print(f"T shape: {T.shape}")

    # Calculate reconstruction error
    D_predicted = S @ T

    mse = np.mean((D - D_predicted) ** 2)
    print(f"Mean squared error: {mse:.6f}")

    return T


if __name__ == "__main__":

    # Example data - this will later be replaced with actual mock scores and spectrograms
    S = np.random.randn(50, 21) # spectograms
    D = np.random.randn(50, 25) # df mock scores

    T = find_transformation(S, D)

    # Save transformation matrix
    np.save("transformation_matrix.npy", T)

    # Reconstruct D
    D_predicted = S @ T

    print("Transformation saved!")
