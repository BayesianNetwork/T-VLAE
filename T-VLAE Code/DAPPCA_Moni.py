import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.neighbors import KernelDensity


###############################################
# KDE Control Limit
###############################################

def kde_control_upper(data, alpha):

    data = data.reshape(-1,1)

    kde = KernelDensity(kernel='gaussian', bandwidth=0.2).fit(data)

    grid = np.linspace(data.min(), data.max()*3, 5000)[:,None]

    log_pdf = kde.score_samples(grid)

    pdf = np.exp(log_pdf)

    cdf = np.cumsum(pdf)

    cdf = cdf / cdf[-1]

    idx = np.searchsorted(cdf, 1-alpha)

    return grid[idx][0]


###############################################
# MMD (Mean Matching)
###############################################

def compute_mmd(x1, x2):

    mean_diff = x1.mean(0) - x2.mean(0)

    return torch.sum(mean_diff**2)


###############################################
# DAPPCA Model
###############################################

class DAPPCA(nn.Module):

    def __init__(self, Num_Var, Num_Ret):

        super().__init__()

        self.W = nn.Parameter(torch.randn(Num_Var, Num_Ret)*0.1)

        self.log_sigma2 = nn.Parameter(torch.tensor(-2.0))


    def forward(self, x):

        W = self.W

        sigma2 = torch.exp(self.log_sigma2)

        M = W.T @ W + sigma2*torch.eye(W.shape[1], device=x.device)

        M_inv = torch.linalg.inv(M)

        # Posterior latent variables
        z = (x @ W) @ M_inv

        return z, W, sigma2


###############################################
# Main Function
###############################################

def DAPPCA_Monitor(Sou, Train, Test, Sign_Leve):

    ###############################################
    # Data Standardization
    ###############################################

    Comi = np.vstack([Train, Sou])

    mu = Comi.mean(axis=0)

    std = Comi.std(axis=0)

    Train = (Train-mu)/std
    Test  = (Test-mu)/std
    Sou   = (Sou-mu)/std

    Num_Train, Num_Var = Train.shape
    Num_Test = Test.shape[0]

    ###############################################
    # Convert to Tensor
    ###############################################

    Sou   = torch.tensor(Sou, dtype=torch.float32)
    Train = torch.tensor(Train, dtype=torch.float32)
    Num_Ret = 5

    ###############################################
    # Model
    ###############################################

    model = DAPPCA(Num_Var, Num_Ret)

    optimizer = optim.Adam(model.parameters(), lr=0.01)

    lambda_mmd = 0.05
    n_epochs = 200


    ###############################################
    # Training
    ###############################################

    for epoch in range(n_epochs):

        optimizer.zero_grad()

        Sou_Lat, W, sigma2 = model(Sou)

        Train_Lat, _, _ = model(Train)

        # Variance maximization
        loss_var = -torch.var(Sou_Lat, dim=0).sum()

        # Domain alignment
        loss_mmd = compute_mmd(Sou_Lat, Train_Lat)

        loss = loss_var + lambda_mmd*loss_mmd

        loss.backward()

        optimizer.step()

        if (epoch+1)%20==0:

            print(f"Epoch {epoch+1}/{n_epochs}  Loss={loss.item():.4f}")


    ###############################################
    # Convert to NumPy
    ###############################################

    W = W.detach().cpu().numpy()

    sigma2 = sigma2.detach().cpu().numpy()

    ###############################################
    # Training Statistics
    ###############################################

    Train_Lat = Train.numpy() @ W @ np.linalg.inv(W.T@W + sigma2*np.eye(Num_Ret))

    Lat_Cov = np.cov(Train_Lat, rowvar=False)

    T2_train = np.diag(
        Train_Lat @ np.linalg.pinv(Lat_Cov) @ Train_Lat.T
    )

    # Residuals
    Train_Recon = Train_Lat @ W.T

    Res_train = Train.numpy() - Train_Recon

    SPE_train = np.sum(Res_train**2, axis=1)


    ###############################################
    # Control Limits
    ###############################################

    T2_limit  = kde_control_upper(T2_train, Sign_Leve)

    SPE_limit = kde_control_upper(SPE_train, Sign_Leve)

    Cont_Limi = np.tile([T2_limit, SPE_limit], (Num_Test,1))


    ###############################################
    # Test Statistics
    ###############################################

    Test_Lat = Test @ W @ np.linalg.inv(W.T@W + sigma2*np.eye(Num_Ret))

    T2_test = np.diag(
        Test_Lat @ np.linalg.pinv(Lat_Cov) @ Test_Lat.T
    )

    Test_Recon = Test_Lat @ W.T

    Res_test = Test - Test_Recon

    SPE_test = np.sum(Res_test**2, axis=1)

    Moni_Stat = np.vstack([T2_test, SPE_test]).T

    return Moni_Stat, Cont_Limi