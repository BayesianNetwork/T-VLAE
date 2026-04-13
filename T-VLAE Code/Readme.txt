This folder contains the code corresponding to the T-VLAE paper. There are five main scripts, which correspond to the following methods:

Main: Transfer learning-based Variational Laplace Autoencoder
Main_CVDA: Canonical Variate Dissimilarity Analysis
Main_TCA: Transfer Component Analysis
Main_TDIC: Transfer Dictionary Learning
Main_DAPPCA: Domain-Adversarial Probabilistic Principal Component Analysis

There are three .mat datasets in total. Among them, CSTR_Steady is the dataset used for the experiments in this work. The other two files contain the experimental results of T-VLAE, which can be verified using T_VLAE_Check to reproduce the performance of the proposed method.

Since both the proposed method and the comparison methods involve random initialization, and clustering procedures also include random initialization, it may be necessary to run the code several times to obtain results consistent with those reported in the paper.