import scipy.io as sio
import matplotlib.pyplot as plt

from TCA_Moni import *
from Moni_Accu import *
from scipy.io import savemat


# Load training and testing data
input_data = sio.loadmat('D:\\文章\\2025年\\Multi-Source Transferable Variational Autoencoder\\Code\\Dataset\\Continuous stirred-tank reactor\\CSTR_Steady.mat')
Sou = input_data['change']
Test = input_data['fault05']
Train = Test[0 : 100, :]

# Perform modeling and monitoring using the TCA-based monitoring method
Moni_Stat, Cont_Limi_Low, Cont_Limi_Upp = TCA_Monitor(Sou, Train, Test, 0.01)

# Calculate the proportion of monitoring statistics exceeding the control limits
Exce_Rat = Moni_Acc_Both(Moni_Stat[1 : 200, :], Cont_Limi_Low[1 : 200, :], Cont_Limi_Upp[1 : 200, :])
print("False alarm rate:", Exce_Rat)

Exce_Rat = Moni_Acc_Both(Moni_Stat[201 : 1200, :], Cont_Limi_Low[201 : 1200, :], Cont_Limi_Upp[201 : 1200, :])
print("Fault detection rate:", Exce_Rat)

