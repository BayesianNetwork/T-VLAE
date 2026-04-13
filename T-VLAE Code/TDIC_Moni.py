import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from KDE_Cont_Limi import *

# MMD computation
def compute_mmd(x1, x2):
    mean_diff = x1.mean(0) - x2.mean(0)
    return torch.sum(mean_diff ** 2)

def TDIC_Monitor(Sou, Train, Test, Sign_Leve):
    """
    This function implements a transfer learning-based dictionary learning model
    for process monitoring.

    :param Sou:        Source domain data (number of samples × number of variables)
    :param Train:      Target domain training data (number of training samples × number of variables)
    :param Test:       Target domain test data (number of test samples × number of variables)
    :param Num_Ret:    Number of retained latent variables
    :param Sign_Leve:  Significance level of the monitoring model, typically set to 0.05 or 0.01
    :return:           Monitoring statistics Moni_Stat and control limits Cont_Limi
    """

    # Standardize the data from all domains
    Comi = np.vstack([Train, Sou])
    Comi_Mu = Comi.mean(axis = 0)
    Comi_Std = Comi.std(axis = 0)
    Train = (Train - Comi_Mu) / Comi_Std
    Test = (Test - Comi_Mu) / Comi_Std
    Sou = (Sou - Comi_Mu) / Comi_Std
    Comi = (Comi - Comi_Mu) / Comi_Std

    # Obtain data information, including sample sizes and variable dimension
    Num_Train, Num_Var = Train.shape
    Num_Test, _ = Test.shape
    Num_Sou, _ = Sou.shape
    Num_Ret = 4

    # Convert data to torch tensor format
    Sou = torch.tensor(Sou, dtype = torch.float32)
    Train = torch.tensor(Train, dtype = torch.float32)
    Test = torch.tensor(Test, dtype = torch.float32)
    Comi = torch.tensor(Comi, dtype = torch.float32)

    # Define the transfer learning-based dictionary learning model
    class TransferDictionary(nn.Module):
        def __init__(self, Num_Var, Num_Ret):
            super().__init__()
            self.D = nn.Parameter(torch.randn(Num_Ret, Num_Var))
            self.alpha = 0.1

        def forward(self, X):
            D = self.D
            Dt = D.T
            DtD = D @ Dt
            I = torch.eye(Num_Ret)
            inv = torch.inverse(DtD + self.alpha * I)
            Z = X @ Dt @ inv
            X_hat = Z @ D
            return Z, X_hat

    # Initialize the model and optimizer
    model = TransferDictionary(Num_Var, Num_Ret)
    optimizer = optim.Adam(model.parameters(), lr = 0.01)

    # Train the transfer learning-based dictionary learning model
    n_epochs = 300
    lambda_mmd = 0.1
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        Zs, Sou_Hat = model(Sou)
        Zt, Train_Hat = model(Train)
        loss_recon = ((Sou - Sou_Hat) ** 2).mean() + ((Train - Train_Hat) ** 2).mean()
        loss_mmd = compute_mmd(Zs, Zt)
        loss = loss_recon + lambda_mmd * loss_mmd
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch + 1}: Loss={loss.item():.4f}, MMD={loss_mmd.item():.4f}")

    # Compute monitoring statistics of the training data and estimate control limits
    model.eval()
    with torch.no_grad():
        Comi_Hidd, Comi_Recon = model(Comi)

    Comi_Hidd = Comi_Hidd.detach().cpu().numpy()
    Comi_Recon = Comi_Recon.detach().cpu().numpy()

    Lat_Cov = np.cov(Comi_Hidd, rowvar = False)
    Moni_Prin = np.diag(Comi_Hidd @ np.linalg.pinv(Lat_Cov) @ Comi_Hidd.T)
    Prin_Limi = kde_control_upper(Moni_Prin, Sign_Leve) * np.ones((Num_Test, 1))

    Comi = Comi.cpu().detach().numpy()
    Comi_Resi = Comi - Comi_Recon
    Moni_Resi = np.diag(Comi_Resi @ Comi_Resi.T)
    Resi_Limi = kde_control_upper(Moni_Resi, Sign_Leve) * np.ones((Num_Test, 1))

    Cont_Limi = np.hstack((Prin_Limi, Resi_Limi))

    # Compute monitoring statistics for the test data
    model.eval()
    with torch.no_grad():
        Test_Hidd, Test_Recon = model(Test)

    Test_Hidd = Test_Hidd.detach().cpu().numpy()
    Test_Recon = Test_Recon.detach().cpu().numpy()

    Moni_Prin = np.diag(Test_Hidd @ np.linalg.pinv(Lat_Cov) @ Test_Hidd.T).reshape(-1,1)

    Test = Test.cpu().detach().numpy()
    Test_Resi = Test - Test_Recon
    Moni_Resi = np.diag(Test_Resi @ Test_Resi.T).reshape(-1,1)

    Moni_Stat = np.hstack((Moni_Prin, Moni_Resi))

    return Moni_Stat, Cont_Limi