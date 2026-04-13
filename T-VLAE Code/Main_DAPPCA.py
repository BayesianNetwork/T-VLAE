import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt

from DAPPCA_Moni import *
from Moni_Accu import *
from scipy.io import savemat


# Load training and testing data
input_data = sio.loadmat('D:\\文章\\2025年\\Multi-Source Transferable Variational Autoencoder\\Code\\Dataset\\Continuous stirred-tank reactor\\CSTR_Steady.mat')
Sou = input_data['change']
Test = input_data['fault05']
Train = Test[0 : 100, :]

# Build the monitoring model using the MTVAE-based monitoring method
Moni_Stat, Cont_Limi = DAPPCA_Monitor(Sou, Train, Test, 0.01)

# Calculate the proportion of monitoring statistics exceeding the control limits
Exce_Rat = Moni_Accuracy(Moni_Stat[201 : 1200, :], Cont_Limi[201 : 1200, :])
print(Exce_Rat)