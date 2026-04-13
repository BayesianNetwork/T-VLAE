import numpy as np
from sklearn.cross_decomposition import CCA

from KDE_Cont_Limi import *

def CVDA_Monitor(Train, Test, Num_Lag, Sign_Leve):
    """
    This function implements CVDA-based process monitoring.

    Inputs:
    Train:      Training data (number of training samples × number of variables)
    Test:       Test data (number of test samples × number of variables)
    Num_Ret:    Number of retained latent variables
    Num_Lag:    Time lag between past variables and future variables
    Sig_Leve:   Significance level, typically set to 0.95 or 0.99

    Outputs:
    Moni_Stat:  Monitoring statistics (number of test samples × number of statistics)
    Cont_Limi:  Monitoring control limits (number of test samples × number of statistics)
    """

    # Standardize the data
    Train_Mu = Train.mean(axis = 0)
    Train_Std = Train.std(axis = 0)
    Train = (Train - Train_Mu) / Train_Std
    Test = (Test - Train_Mu) / Train_Std

    # Obtain data information, including the numbers of training/testing samples and variables
    Num_Train, Num_Var = Train.shape
    Num_Test, _ = Test.shape

    # Divide the training and testing data into past and future parts
    Train_Pre = Train[0 : Num_Train - Num_Lag, :]
    Train_Pos = Train[Num_Lag : Num_Train, :]
    Test_Pre = Test[0 : Num_Test - Num_Lag, :]
    Test_Pos = Test[Num_Lag : Num_Test, :]
    Num_Ret = 4

    # Build the CCA model using the training data and compute projection matrices
    cca = CCA(n_components = Num_Ret)
    cca.fit(Train_Pre, Train_Pos)
    Pre_Proj = cca.x_weights_   # Projection matrix for input (past) data: variables × retained variables
    Pos_Proj = cca.y_weights_   # Projection matrix for output (future) data: variables × retained variables

    # Compute monitoring statistics for the training data and estimate the corresponding control limits
    Fea_Pre = Train_Pre @ Pre_Proj
    Fea_Pos = Train_Pos @ Pos_Proj
    Train_Fea = np.hstack((Fea_Pre, Fea_Pos))
    Train_Cov = np.cov(Train_Fea, rowvar = False)
    Moni_Prin = np.diag(Train_Fea @ np.linalg.pinv(Train_Cov) @ Train_Fea.T)
    Prin_Limi = kde_control_upper(Moni_Prin, Sign_Leve) * np.ones((Num_Test - Num_Lag, 1))

    Resi_Pre = Train_Pre @ (np.eye(Num_Var) - (Pre_Proj @ Pre_Proj.T))
    Resi_Pos = Train_Pos @ (np.eye(Num_Var) - (Pos_Proj @ Pos_Proj.T))
    Train_Resi = np.hstack((Resi_Pre, Resi_Pos))
    Moni_Resi = np.diag(Train_Resi @ Train_Resi.T)
    Resi_Limi = kde_control_upper(Moni_Resi, Sign_Leve) * np.ones((Num_Test - Num_Lag, 1))

    Diff_Fea = Fea_Pos - Fea_Pre
    Diff_Cov = np.cov(Diff_Fea, rowvar = False)
    Moni_Diff = np.diag(Diff_Fea @ np.linalg.pinv(Diff_Cov) @ Diff_Fea.T)
    Diff_Limi = kde_control_upper(Moni_Diff, Sign_Leve) * np.ones((Num_Test - Num_Lag, 1))

    Cont_Limi = np.hstack((Prin_Limi, Resi_Limi, Diff_Limi))

    # Compute monitoring statistics for the test data
    Fea_Pre = Test_Pre @ Pre_Proj
    Fea_Pos = Test_Pos @ Pos_Proj
    Test_Fea = np.hstack((Fea_Pre, Fea_Pos))
    Moni_Prin = np.diag(Test_Fea @ np.linalg.pinv(Train_Cov) @ Test_Fea.T).reshape(-1,1)

    Resi_Pre = Test_Pre @ (np.eye(Num_Var) - (Pre_Proj @ Pre_Proj.T))
    Resi_Pos = Test_Pos @ (np.eye(Num_Var) - (Pos_Proj @ Pos_Proj.T))
    Test_Resi = np.hstack((Resi_Pre, Resi_Pos))
    Moni_Resi = np.diag(Test_Resi @ Test_Resi.T).reshape(-1,1)

    Diff_Fea = Fea_Pos - Fea_Pre
    Moni_Diff = np.diag(Diff_Fea @ np.linalg.pinv(Diff_Cov) @ Diff_Fea.T).reshape(-1,1)

    Moni_Stat = np.hstack((Moni_Prin, Moni_Resi, Moni_Diff))

    return Moni_Stat, Cont_Limi