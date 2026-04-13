
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt

from CVDA_Moni import *
from Moni_Accu import *
from scipy.io import savemat


# Load training and testing data
input_data = sio.loadmat('D:\\文章\\2025年\\Multi-Source Transferable Variational Autoencoder\\Code\\Dataset\\Continuous stirred-tank reactor\\CSTR_Steady.mat')
Train = input_data['change']
Test = input_data['fault05']

# Perform monitoring using the CVDA-based monitoring method
Moni_Stat, Cont_Limi = CVDA_Monitor(Train, Test, 8, 0.01)

# Calculate the proportion of monitoring statistics exceeding the control limits
Exce_Rat = Moni_Accuracy(Moni_Stat[1 : 200, :], Cont_Limi[1 : 200, :])
print("False alarm rate:", Exce_Rat)

Exce_Rat = Moni_Accuracy(Moni_Stat[201 : 1200, :], Cont_Limi[201 : 1200, :])
print("Fault detection rate:", Exce_Rat)