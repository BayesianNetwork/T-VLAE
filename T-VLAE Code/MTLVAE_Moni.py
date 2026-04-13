import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import time
from KDE_Cont_Limi import *


# Define a Laplace kernel function
def laplace_kernel(x, y, sigma=1.0):
    """Compute Laplace kernel matrix: k(x, y) = exp(-||x - y||_1 / sigma)"""
    x = x.unsqueeze(1)  # shape: (N, 1, D)
    y = y.unsqueeze(0)  # shape: (1, M, D)
    dist = torch.abs(x - y).sum(2)  # shape: (N, M)
    return torch.exp(-dist / sigma)

# Define MMD loss function based on Laplace kernel
def mmd_laplace(x, y, sigma=1.0):
    """MMD loss based on Laplace kernel"""
    K_xx = laplace_kernel(x, x, sigma)
    K_yy = laplace_kernel(y, y, sigma)
    K_xy = laplace_kernel(x, y, sigma)
    m = x.size(0)
    n = y.size(0)

    # Remove diagonal terms to prevent bias (optional)
    K_xx = K_xx - torch.diag(torch.diag(K_xx))
    K_yy = K_yy - torch.diag(torch.diag(K_yy))
    loss = K_xx.sum() / (m * (m - 1)) + K_yy.sum() / (n * (n - 1)) - 2 * K_xy.mean()
    return loss

def MTLVAE_Monitor(Sou, Train, Test, Num_Ret, Sign_Leve):
    """
    This function implements a Multi-source Transferable Laplace Variational Autoencoder with attention mechanism
    :param Sou:          Source domain data, can be divided into multiple operating conditions through clustering analysis     samples * variables
    :param Train:        Training data, i.e., target domain data        samples * variables
    :param Test:         Test data, generally also target domain data   samples * variables
    :param Num_Ret:      Number of retained latent variables, i.e., hidden neuron count
    :param Sign_Leve:    Significance level, typically set to 0.05 or 0.01
    :return:             Returns monitoring control limits Cont_Limi and monitoring statistics Moni_Stat for test data
    """

    # Standardize source and target domain data separately
    # For monitoring statistics calculation, standardization must be reference-based on training data
    Comb = np.vstack([Sou, Train])
    Comb_Min = np.min(Comb, axis = 0)
    Comb_Diff = np.max(Comb, axis = 0) - np.min(Comb, axis = 0)
    Train = (Train - Comb_Min) / Comb_Diff
    Test = (Test - Comb_Min) / Comb_Diff
    Sou = (Sou - Comb_Min) / Comb_Diff


    # diff = np.abs(Train - Test[1 : 100, :])
    # max_data_diff = np.max(diff, axis = 0)
    # print("Maximum difference in raw data:", max_data_diff)

    # Read data information and set hidden neuron count
    Num_Train, Num_Var = Train.shape
    Num_Test, _ = Test.shape
    Num_Sou, _ = Sou.shape

    Num_Mid = round((Num_Var + Num_Ret) / 2)
    Num_Hid = round((Num_Ret + Num_Mid) / 2)

    # Cluster source domain data with Num_Cluster clusters
    # After clustering, source data is divided into different clusters
    Num_Cluster = 3
    kmeans = KMeans(n_clusters = Num_Cluster)
    kmeans.fit(Sou)
    labels = kmeans.labels_
    Sou00 = Sou[labels == 0, :]
    Sou01 = Sou[labels == 1, :]
    Sou02 = Sou[labels == 2, :]

    # Convert data format and concatenate all source domain data
    Sou = torch.tensor(Sou, dtype = torch.float32)
    Sou00 = torch.tensor(Sou00, dtype = torch.float32)
    Sou01 = torch.tensor(Sou01, dtype = torch.float32)
    Sou02 = torch.tensor(Sou02, dtype = torch.float32)

    Train = torch.tensor(Train, dtype = torch.float32)
    Test = torch.tensor(Test, dtype = torch.float32)

    # Calculate weights for each source domain
    # Use Laplace kernel-based Maximum Mean Discrepancy (MMD) distance
    # Larger MMD distance indicates greater dataset difference, so assign smaller weights
    # Use reciprocal of distance and normalize
    weight00 = 1 / (mmd_laplace(Sou00, Train))
    weight01 = 1 / (mmd_laplace(Sou01, Train))
    weight02 = 1 / (mmd_laplace(Sou02, Train))
    weight = weight00 + weight01 + weight02
    w00 = weight00 / weight
    w01 = weight01 / weight
    w02 = weight02 / weight

    # Convert data to torch format with batch size 64
    bsize = 200
    Sou_Loader00 = DataLoader(TensorDataset(Sou00), batch_size = bsize, shuffle = True)
    Sou_Loader01 = DataLoader(TensorDataset(Sou01), batch_size = bsize, shuffle = True)
    Sou_Loader02 = DataLoader(TensorDataset(Sou02), batch_size = bsize, shuffle = True)
    Sou_Loader = DataLoader(TensorDataset(Sou), batch_size = bsize, shuffle = True)
    Train_Loader = DataLoader(TensorDataset(Train), batch_size = bsize, shuffle = True)

    # Attention module
    class SelfAttention(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.q = nn.Linear(dim, dim)
            self.k = nn.Linear(dim, dim)
            self.v = nn.Linear(dim, dim)
            self.scale = dim ** -0.5

        def forward(self, x):
            q = self.q(x)
            k = self.k(x)
            v = self.v(x)
            attn = torch.softmax(q.transpose(0, 1) @ k * self.scale, dim=-1)
            out = attn @ v.transpose(0, 1)
            out = out.transpose(0, 1)
            return out

    # VAE model with attention mechanism using Laplace distribution
    class LaplaceAttentionVAE(nn.Module):
        def __init__(self, latent_dim = Num_Ret):
            super().__init__()
            self.encoder_fc = nn.Sequential(
                nn.Linear(Num_Var, Num_Mid), nn.ReLU(),
                nn.Linear(Num_Mid, Num_Hid), nn.ReLU()
            )
            self.attn = SelfAttention(Num_Hid)
            self.fc_mu = nn.Linear(Num_Hid, latent_dim)
            self.fc_b = nn.Linear(Num_Hid, latent_dim)
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, Num_Hid), nn.ReLU(),
                nn.Linear(Num_Hid, Num_Mid), nn.ReLU(),
                nn.Linear(Num_Mid, Num_Var)
            )

        def encode(self, x):
            h = self.encoder_fc(x)
            h_attn = self.attn(h)
            mu = self.fc_mu(h_attn)
            b = F.softplus(self.fc_b(h_attn)) + 1e-10
            return mu, b

        def reparameterize(self, mu, b):
            eps = torch.rand_like(mu) - 0.5
            z = mu - b * torch.sign(eps) * torch.log(1 - 2 * torch.abs(eps) + 1e-10)
            return z

        def decode(self, z):
            return self.decoder(z)

        def forward(self, x, inference=False):
            mu, b = self.encode(x)  # Call encode instead of self.encoder
            if inference:
                z = mu
            else:
                z = self.reparameterize(mu, b)
            x_recon = self.decode(z)
            return x_recon, mu, b, z

    # Define loss function
    def vae_loss(x_hat, x, mu, b):
        recon = F.mse_loss(x_hat, x, reduction = 'mean')
        KL = (-torch.log(b) + torch.abs(mu) + b - 1).sum(dim=1).mean()    # Simplified result compared to L(0, 1)
        return recon + 0.5 * KL

    # Train the constructed model

    # start_time = time.time()

    model = LaplaceAttentionVAE()
    optimizer = torch.optim.Adam(model.parameters(), lr = 1e-3)
    lambda_sou = 1
    lambda_mmd = 0.1
    num_epoch = 100

    # Batch training using the dataset with largest data volume to ensure all data is utilized
    loaders = [Sou_Loader00, Sou_Loader01, Sou_Loader02, Train_Loader]
    iters = [iter(loader) for loader in loaders]
    steps_per_epoch = max(len(loader) for loader in loaders)

    for epoch in range(num_epoch):
        model.train()
        total_loss = 0
        for _ in range(steps_per_epoch):
            batch = []
            for i, loader in enumerate(loaders):
                try:
                    data = next(iters[i])
                except StopIteration:
                    iters[i] = iter(loader)
                    data = next(iters[i])
                batch.append(data[0])
            xs00, xs01, xs02, xt = batch

            # Compute VAE model reconstruction results and latent variable distributions
            x_hat_s00, mu_s00, b_s00, z_s00 = model(xs00)
            x_hat_s01, mu_s01, b_s01, z_s01 = model(xs01)
            x_hat_s02, mu_s02, b_s02, z_s02 = model(xs02)
            x_hat_t, mu_t, b_t, z_t = model(xt)

            # Calculate VAE loss for target domain and each source domain, source losses aggregated as weighted sum
            loss_t = vae_loss(x_hat_t, xt, mu_t, b_t)
            loss_s00 = vae_loss(x_hat_s00, xs00, mu_s00, b_s00)
            loss_s01 = vae_loss(x_hat_s01, xs01, mu_s01, b_s01)
            loss_s02 = vae_loss(x_hat_s02, xs02, mu_s02, b_s02)
            loss_s = w00 * loss_s00 + w01 * loss_s01 + w02 * loss_s02

            # MMD distance between each source domain and target domain, aggregated as weighted sum
            mmd_loss00 = mmd_laplace(z_s00, z_t)
            mmd_loss01 = mmd_laplace(z_s01, z_t)
            mmd_loss02 = mmd_laplace(z_s02, z_t)
            mmd_loss = w00 * mmd_loss00 + w01 * mmd_loss01 + w02 * mmd_loss02

            # Final model loss function: target VAE loss + source VAE loss + MMD alignment loss
            loss = loss_t + lambda_sou * loss_s + lambda_mmd * mmd_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch + 1}: Loss = {total_loss:.4f}")
    print("loss_t = ", loss_t)
    print("loss_s = ", loss_s)
    print("mmd_loss = ", mmd_loss)

    # end_time = time.time()
    # elapsed_time = end_time - start_time
    # print(f"Total Elapsed time: {elapsed_time:.4f} seconds")

    # Process training data and calculate monitoring statistics
    # inference = True means no resampling, using expectations for reconstruction to avoid randomness
    # x_hat, mu, b, z = model(x)
    # x_hat: VAE reconstruction result
    # mu: mean of latent variables from VAE
    # z: resampled result following Laplace distribution with mean mu and scale parameter b

    # Set model to evaluation mode, only need to call once
    model.eval()

    # Create arrays for storage
    Comi = torch.cat((Train, Sou), dim=0)
    Comi_Hidd = np.zeros((Num_Train + Num_Sou, Num_Ret))
    Comi_Recon = np.zeros((Num_Train + Num_Sou, Num_Var))

    # Disable gradient computation with torch.no_grad()
    with torch.no_grad():
        for t in range(Num_Train + Num_Sou):
            Comi_T = Comi[t, :]  # Extract sample
            Comi_T = Comi_T.unsqueeze(0)  # Convert to batch input

            # Inference
            Recon_T, Hidd_T, _, _ = model(Comi_T, inference=True)

            # Convert to NumPy array and store results
            Comi_Hidd[t, :] = Hidd_T.cpu().numpy().astype(np.float64)
            Comi_Recon[t, :] = Recon_T.cpu().numpy().astype(np.float64)

    Comi_Hidd_Mean = np.mean(Comi_Hidd, axis=0)
    Comi_Hidd = Comi_Hidd - Comi_Hidd_Mean
    Lat_Cov = np.cov(Comi_Hidd, rowvar = False)
    CMoni_Prin = np.diag(Comi_Hidd @ np.linalg.pinv(Lat_Cov) @ Comi_Hidd.T)
    Prin_Limi = kde_control_upper(CMoni_Prin, Sign_Leve) * np.ones((Num_Test, 1))

    Comi_Resi = Comi.numpy().astype(np.float64) - Comi_Recon
    Comi_Resi_Mean = np.mean(Comi_Resi, axis=0)
    Comi_Resi = Comi_Resi - Comi_Resi_Mean
    Res_Cov = np.cov(Comi_Resi, rowvar = False)
    CMoni_Resi = np.diag(Comi_Resi @ np.linalg.pinv(Res_Cov) @ Comi_Resi.T)
    Resi_Limi = kde_control_upper(CMoni_Resi, Sign_Leve) * np.ones((Num_Test, 1))

    Cont_Limi = np.hstack((Prin_Limi, Resi_Limi))

    # Create arrays for storage
    Test_Hidd = np.zeros((Num_Test, Num_Ret))
    Test_Recon = np.zeros((Num_Test, Num_Var))

    # Disable gradient computation with torch.no_grad()
    with torch.no_grad():
        for t in range(Num_Test):
            Test_T = Test[t, :]  # Extract sample
            Test_T = Test_T.unsqueeze(0)  # Convert to batch input

            # start_time = time.time()  # 记录开始时间

            # Inference
            Recon_T, Hidd_T, _, _ = model(Test_T, inference=True)

            # end_time = time.time()  # 记录结束时间
            # elapsed_time = end_time - start_time
            # print(f"Elapsed time: {elapsed_time:.4f} seconds")

            # Convert to NumPy array and store results
            Test_Hidd[t, :] = Hidd_T.cpu().numpy().astype(np.float64)
            Test_Recon[t, :] = Recon_T.cpu().numpy().astype(np.float64)

    Test_Hidd = Test_Hidd - Comi_Hidd_Mean
    Moni_Prin = np.diag(Test_Hidd @ np.linalg.pinv(Lat_Cov) @ Test_Hidd.T).reshape(-1, 1)

    Test_Resi = Test.numpy().astype(np.float64) - Test_Recon
    Test_Resi = Test_Resi - Comi_Resi_Mean
    Moni_Resi = np.diag(Test_Resi @ np.linalg.pinv(Res_Cov) @ Test_Resi.T).reshape(-1, 1)
    Moni_Stat = np.hstack((Moni_Prin, Moni_Resi))

    diff = np.abs(CMoni_Prin[0 : 200] - Moni_Prin[0 : 200, :].squeeze()).max()
    print("Maximum difference in first 200 elements of system changes:", diff)

    diff = np.abs(CMoni_Resi[0 : 200] - Moni_Resi[0 : 200, :].squeeze()).max()
    print("Maximum difference in first 200 elements of reconstruction residuals:", diff)

    return Moni_Stat, Cont_Limi