# This code is used to test the performance of various basic condition monitoring algorithms
# It also provides references for invoking these methods

import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt

from MTLVAE_Moni import *
from Moni_Accu import *
from scipy.io import savemat


# Load training and testing data
input_data = sio.loadmat('D:\\文章\\2025年\\Multi-Source Transferable Variational Autoencoder\\Code\\Dataset\\Continuous stirred-tank reactor\\CSTR_Steady.mat')
Sou = input_data['change']
Test = input_data['fault06']
Train = Test[0 : 100, :]

# Test_add = np.vstack([Test, Train, Sou])

# Modeling and monitoring using MTVAE-based monitoring method
Moni_Stat, Cont_Limi = MTLVAE_Monitor(Sou, Train, Test, 6, 0.01)

Fault05TVAE = {'M_Stat': Moni_Stat,
               'C_Limi': Cont_Limi}
savemat('Fault05TVAE.mat', Fault05TVAE)

# Calculate the proportion of monitoring statistics exceeding the limits
Exce_Rat = Moni_Accuracy(Moni_Stat[1 : 200, :], Cont_Limi[1 : 200, :])
print("False alarm rate:", Exce_Rat)
Exce_Rat = Moni_Accuracy(Moni_Stat[201 : 1200, :], Cont_Limi[201 : 1200, :])
print("Detection rate:", Exce_Rat)

# Plot monitoring results
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

# --- A^2 Statistic ---
# Original scale
axes[0, 0].plot(Moni_Stat[:, 0], color='black', label='Monitoring Indices')
axes[0, 0].plot(Cont_Limi[:, 0], color='red', label='Control Limit')
axes[0, 0].set_title("A^2 Statistic (linear scale)")
axes[0, 0].set_xlabel("Sample Index")
axes[0, 0].set_ylabel("Monitoring Index")
axes[0, 0].legend()
axes[0, 0].grid(True)

# Logarithmic scale
axes[0, 1].plot(Moni_Stat[:, 0], color='black', label='Monitoring Indices')
axes[0, 1].plot(Cont_Limi[:, 0], color='red', label='Control Limit')
axes[0, 1].set_yscale('log')
axes[0, 1].set_title("A^2 Statistic (log scale)")
axes[0, 1].set_xlabel("Sample Index")
axes[0, 1].set_ylabel("Monitoring Index (log)")
axes[0, 1].legend()
axes[0, 1].grid(True, which="both")

# --- SPE Statistic ---
# Original scale
axes[1, 0].plot(Moni_Stat[:, 1], color='black', label='Monitoring Indices')
axes[1, 0].plot(Cont_Limi[:, 1], color='red', label='Control Limit')
axes[1, 0].set_title("SPE Statistic (linear scale)")
axes[1, 0].set_xlabel("Sample Index")
axes[1, 0].set_ylabel("Monitoring Index")
axes[1, 0].legend()
axes[1, 0].grid(True)

# Logarithmic scale
axes[1, 1].plot(Moni_Stat[:, 1], color='black', label='Monitoring Indices')
axes[1, 1].plot(Cont_Limi[:, 1], color='red', label='Control Limit')
axes[1, 1].set_yscale('log')
axes[1, 1].set_title("SPE Statistic (log scale)")
axes[1, 1].set_xlabel("Sample Index")
axes[1, 1].set_ylabel("Monitoring Index (log)")
axes[1, 1].legend()
axes[1, 1].grid(True, which="both")

plt.tight_layout()
plt.show()