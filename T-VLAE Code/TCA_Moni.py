import numpy as np
from KDE_Cont_Limi import kde_control_upper, kde_control_both


# -------------------- RBF Kernel Function --------------------
def rbf_kernel(X, Y=None, sigma=1.5):
    """Compute the RBF kernel matrix"""
    if Y is None:
        Y = X
    X_norm = np.sum(X**2, axis=1, keepdims=True)
    Y_norm = np.sum(Y**2, axis=1, keepdims=True)
    K = X_norm + Y_norm.T - 2 * X @ Y.T
    return np.exp(-K / (2 * sigma**2))


# -------------------- TCA Algorithm --------------------
def TCA(Xs, Xt, dim, mu=1e-2, sigma=1.5, jitter=1e-6):
    """
    Transfer Component Analysis

    Inputs:
        Xs  Source domain data (ns × d)
        Xt  Target domain data (nt × d)
        dim Number of retained dimensions

    Outputs:
        A   Projection matrix (n × dim)
        X   Combined data (n × d)
    """
    X = np.vstack([Xs, Xt])
    ns, nt = Xs.shape[0], Xt.shape[0]
    n = ns + nt

    K = rbf_kernel(X, sigma=sigma)
    H = np.eye(n) - np.ones((n, n)) / n

    e = np.zeros((n, 1))
    e[:ns] = 1.0 / ns
    e[ns:] = -1.0 / nt
    L = e @ e.T

    KLK = K @ L @ K
    KHK = K @ H @ K

    left = KLK + mu * np.eye(n)
    right = KHK + jitter * np.eye(n)

    # Symmetrization
    left = (left + left.T) / 2.0
    right = (right + right.T) / 2.0

    # Generalized eigenvalue decomposition
    vals, vecs = np.linalg.eigh(np.linalg.pinv(right) @ left)
    idx = np.argsort(vals)
    A = vecs[:, idx[:dim]]  # (n × dim)

    return A, X


# -------------------- TCA-based Monitoring Algorithm --------------------
def TCA_Monitor(Sou, Train, Test, Sign_Leve, sigma=1.5):
    """
    TCA-based process monitoring

    Inputs:
        Sou       Source domain data (ns × d)
        Train     Training data (nt × d)
        Test      Test data (n_test × d)
        Num_Ret   Number of retained latent variables
        Sign_Leve Confidence level (0.95 / 0.99)

    Outputs:
        Moni_Stat Monitoring statistics for test data (n_test × 2),
                  the first column is the principal component statistic,
                  and the second column is the SPE residual
        Cont_Limi Control limits (n_test × 2)
    """
    # Standardization (using the source domain as the reference)
    mu = Sou.mean(axis=0)
    std = Sou.std(axis=0)
    std[std == 0] = 1e-8
    Sou = (Sou - mu) / std
    Train = (Train - mu) / std
    Test = (Test - mu) / std

    ns, d = Sou.shape
    nt, _ = Train.shape
    ntest, _ = Test.shape
    Num_Ret = 6

    # TCA mapping
    A, Com = TCA(Sou, Train, Num_Ret, sigma=sigma)

    # Compute kernel matrices
    K_Sou = rbf_kernel(Sou, Com, sigma=sigma)      # (ns × (ns+nt))
    K_Train = rbf_kernel(Train, Com, sigma=sigma)  # (nt × (ns+nt))
    K_Test = rbf_kernel(Test, Com, sigma=sigma)    # (ntest × (ns+nt))

    # Latent variable representations
    Z_Sou = K_Sou @ A
    Z_Train = K_Train @ A
    Z_Test = K_Test @ A

    # ---------------- Principal Component Statistic (T²) ----------------
    Z_Com = np.vstack([Z_Sou, Z_Train])
    Lat_Cov = np.cov(Z_Com, rowvar=False)
    Lat_Cov += 1e-6 * np.eye(Lat_Cov.shape[0])  # Prevent singularity

    # Training distribution
    Moni_Prin_train = np.diag(Z_Com @ np.linalg.pinv(Lat_Cov) @ Z_Com.T)

    # Test statistics
    Moni_Prin = np.diag(Z_Test @ np.linalg.pinv(Lat_Cov) @ Z_Test.T)

    # Control limits
    lower, upper = kde_control_both(Moni_Prin_train, Sign_Leve)
    Prin_Limi_Low = lower * np.ones((ntest, 1))
    Prin_Limi_Upp = upper * np.ones((ntest, 1))

    # ---------------- SPE Residual Statistic (in kernel space) ----------------
    # Define SPE using the reconstruction error in kernel space
    # R = I - AA^T (projection residual in kernel space)
    P = A @ A.T   # (n × n)
    R = np.eye(P.shape[0]) - P

    # Training residuals
    Resi_train = np.diag(K_Sou @ R @ K_Sou.T)

    # Test residuals
    Moni_Resi = np.diag(K_Test @ R @ K_Test.T)

    # Control limits
    lower, upper = kde_control_both(Resi_train, Sign_Leve)
    Resi_Limi_Low = lower * np.ones((ntest, 1))
    Resi_Limi_Upp = upper * np.ones((ntest, 1))

    # ---------------- Output ----------------
    Moni_Stat = np.hstack((Moni_Prin.reshape(-1, 1), Moni_Resi.reshape(-1, 1)))
    Cont_Limi_Low = np.hstack((Prin_Limi_Low, Resi_Limi_Low))
    Cont_Limi_Upp = np.hstack((Prin_Limi_Upp, Resi_Limi_Upp))

    return Moni_Stat, Cont_Limi_Low, Cont_Limi_Upp