from scipy.stats import gaussian_kde
from scipy.interpolate import interp1d
import numpy as np

def kde_control_upper(x, alpha, grid_size=10000):
    kde = gaussian_kde(x)
    x_grid = np.linspace(x.min() - 1, x.max() + 1, grid_size)
    pdf = kde(x_grid)
    cdf = np.cumsum(pdf)
    cdf /= cdf[-1]
    cdf_inv = interp1d(cdf, x_grid)
    upper = cdf_inv(1 - alpha)
    return float(upper)

def kde_control_both(x, alpha, grid_size=10000):
    kde = gaussian_kde(x)
    x_grid = np.linspace(x.min() - 1, x.max() + 1, grid_size)
    pdf = kde(x_grid)
    cdf = np.cumsum(pdf)
    cdf /= cdf[-1]
    cdf_inv = interp1d(cdf, x_grid)
    lower = cdf_inv(alpha / 2)
    upper = cdf_inv(1 - alpha / 2)
    return float(lower), float(upper)



# Laplace核函数
def laplace_kernel(u):
    return 0.5 * np.exp(-np.abs(u))

# KDE with Laplace kernel
def kde_laplace(x_grid, data, bandwidth=1.0):
    n = len(data)
    est = np.zeros_like(x_grid)
    for xi in data:
        est += laplace_kernel((x_grid - xi) / bandwidth)
    est /= (n * bandwidth)
    return est

# 计算控制限
def kde_control_lap(data, alpha=0.05, grid_size=1000, bandwidth=1.0):
    # 生成密度估计
    x_grid = np.linspace(data.min() - 1, data.max() + 1, grid_size)
    pdf = kde_laplace(x_grid, data, bandwidth)

    # 归一化pdf
    pdf /= np.trapz(pdf, x_grid)  # 确保积分为1

    # 计算cdf
    cdf = np.cumsum(pdf) * (x_grid[1] - x_grid[0])
    cdf /= cdf[-1]

    # 反函数插值
    cdf_inv = interp1d(cdf, x_grid, bounds_error=False, fill_value="extrapolate")

    # 上限 (1 - alpha)分位点
    upper = float(cdf_inv(1 - alpha))
    return upper

