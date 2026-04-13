import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
import os
from Moni_Accu import *

# Method 1: Directly specify filename for reading
filename = 'Fault05TVLAE 0.9309 and 0.9780.mat'
# filename = 'Fault06TVLAE 0.9459 and 0.9770.mat'

try:
    # Load .mat data
    data = sio.loadmat(filename)

    # Extract C_Limi and M_Stat arrays
    C_Limi = data['C_Limi']  # Control limit array
    M_Stat = data['M_Stat']  # Monitoring statistics array

    # Check array shapes
    print(f"Loading successful!")
    print(f"C_Limi shape: {C_Limi.shape}")
    print(f"M_Stat shape: {M_Stat.shape}")

    # Calculate the proportion of monitoring statistics exceeding the limits
    Exce_Rat = Moni_Accuracy(M_Stat[1:200, :], C_Limi[1:200, :])
    print("False alarm rate:", Exce_Rat)
    Exce_Rat = Moni_Accuracy(M_Stat[201:1200, :], C_Limi[201:1200, :])
    print("Detection rate:", Exce_Rat)

    # Plot monitoring results
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # --- A^2 Statistic ---
    # Original scale
    axes[0, 0].plot(M_Stat[:, 0], color='black', label='Monitoring Indices')
    axes[0, 0].plot(C_Limi[:, 0], color='red', label='Control Limit')
    axes[0, 0].set_title("A^2 Statistic (linear scale)")
    axes[0, 0].set_xlabel("Sample Index")
    axes[0, 0].set_ylabel("Monitoring Index")
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    # Logarithmic scale
    axes[0, 1].plot(M_Stat[:, 0], color='black', label='Monitoring Indices')
    axes[0, 1].plot(C_Limi[:, 0], color='red', label='Control Limit')
    axes[0, 1].set_yscale('log')
    axes[0, 1].set_title("A^2 Statistic (log scale)")
    axes[0, 1].set_xlabel("Sample Index")
    axes[0, 1].set_ylabel("Monitoring Index (log)")
    axes[0, 1].legend()
    axes[0, 1].grid(True, which="both")

    # --- SPE Statistic ---
    # Original scale
    axes[1, 0].plot(M_Stat[:, 1], color='black', label='Monitoring Indices')
    axes[1, 0].plot(C_Limi[:, 1], color='red', label='Control Limit')
    axes[1, 0].set_title("SPE Statistic (linear scale)")
    axes[1, 0].set_xlabel("Sample Index")
    axes[1, 0].set_ylabel("Monitoring Index")
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    # Logarithmic scale
    axes[1, 1].plot(M_Stat[:, 1], color='black', label='Monitoring Indices')
    axes[1, 1].plot(C_Limi[:, 1], color='red', label='Control Limit')
    axes[1, 1].set_yscale('log')
    axes[1, 1].set_title("SPE Statistic (log scale)")
    axes[1, 1].set_xlabel("Sample Index")
    axes[1, 1].set_ylabel("Monitoring Index (log)")
    axes[1, 1].legend()
    axes[1, 1].grid(True, which="both")

    plt.tight_layout()
    plt.show()

except FileNotFoundError:
    print(f"Error: File '{filename}' not found")
    print(f"Current working directory: {os.getcwd()}")
    print(f"Files in directory:")
    for file in os.listdir('.'):
        if file.endswith('.mat'):
            print(f"  - {file}")

except KeyError as e:
    print(f"Error: Missing variable {e} in file")
    if 'data' in locals():
        print(f"Variables in file:")
        for key in data.keys():
            if not key.startswith('__'):
                print(f"  - {key}: {data[key].shape if hasattr(data[key], 'shape') else 'scalar'}")

except Exception as e:
    print(f"Error occurred while reading or processing data: {e}")
    import traceback
    traceback.print_exc()