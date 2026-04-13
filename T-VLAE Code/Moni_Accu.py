import numpy as np

def Moni_Accuracy(Moni_Stat, Cont_Limi):
    """
    This function calculates the proportion of monitoring statistics that exceed
    the control limits, i.e., the false alarm rate or monitoring rate.

    Inputs:
    Moni_Stat:   Monitoring statistics of the test data
                 (number of test samples × number of statistics)
    Cont_Limi:   Corresponding control limits of the monitoring statistics
                 (number of test samples × number of statistics)

    Output:
    Exce_Rat:    Proportion of samples exceeding the control limits
    """

    # Obtain the dimensions of the input data
    Num_Sam, Num_Stat = Moni_Stat.shape
    Exce_Rat = np.zeros((Num_Stat, 1))

    Error = Moni_Stat - Cont_Limi

    # Calculate the proportion of samples exceeding the control limits
    for num in range(Num_Stat):
        count = np.sum(Error[:, num] > 0)
        Exce_Rat[num, 0] = count / Num_Sam

    return Exce_Rat


def Moni_Acc_Both(Moni_Stat, Cont_Limi_Low, Cont_Limi_Upp):
    """
    This function calculates the proportion of monitoring statistics that exceed
    the control limits (considering both lower and upper limits).

    Inputs:
    Moni_Stat:        Monitoring statistics of the test data
                      (number of test samples × number of statistics)
    Cont_Limi_Low:    Lower control limits of the monitoring statistics
    Cont_Limi_Upp:    Upper control limits of the monitoring statistics

    Output:
    Exce_Rat:         Proportion of samples exceeding the control limits
    """

    Num_Sam, Num_Stat = Moni_Stat.shape
    Exce_Rat = np.zeros((Num_Stat, 1))

    # Calculate the proportion of samples exceeding the limits,
    # including both lower and upper bounds
    for num in range(Num_Stat):
        count = 0
        for time in range(Num_Sam):
            element = Moni_Stat[time, num]
            if Cont_Limi_Low[time, num] < element < Cont_Limi_Upp[time, num]:
                count += 1
        Exce_Rat[num, 0] = (Num_Sam - count) / Num_Sam

    return Exce_Rat