"""线性方程组求解器"""

import numpy as np


def gaussian_elimination(A, b):
    """
    高斯消元法（直接法）
    
    参数:
        A: 系数矩阵
        b: 右端向量
    返回:
        解向量
    """
    n = len(b)
    # 创建增广矩阵
    Ab = np.column_stack([A.astype(float), b.astype(float)])
    
    # 前向消元
    for k in range(n-1):
        # 选主元
        max_idx = np.argmax(np.abs(Ab[k:, k])) + k
        if max_idx != k:
            Ab[[k, max_idx]] = Ab[[max_idx, k]]
        
        # 消元
        for i in range(k+1, n):
            factor = Ab[i, k] / Ab[k, k]
            Ab[i, k:] -= factor * Ab[k, k:]
    
    # 回代
    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        x[i] = (Ab[i, -1] - np.dot(Ab[i, i+1:n], x[i+1:n])) / Ab[i, i]
    
    return x


def lu_decomposition(A):
    """
    LU分解
    
    参数:
        A: 系数矩阵
    返回:
        L: 下三角矩阵
        U: 上三角矩阵
    """
    n = A.shape[0]
    L = np.eye(n)
    U = A.astype(float).copy()
    
    for k in range(n-1):
        for i in range(k+1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] -= L[i, k] * U[k, k:]
    
    return L, U


def jacobi_iteration(A, b, x0=None, max_iter=1000, tol=1e-6):
    """
    雅可比迭代法
    
    参数:
        A: 系数矩阵
        b: 右端向量
        x0: 初始猜测
        max_iter: 最大迭代次数
        tol: 收敛容差
    返回:
        解向量, 迭代次数
    """
    n = len(b)
    if x0 is None:
        x = np.zeros(n)
    else:
        x = x0.copy()
    
    x_new = np.zeros(n)
    
    for iter_count in range(max_iter):
        for i in range(n):
            sum_val = np.dot(A[i, :], x) - A[i, i] * x[i]
            x_new[i] = (b[i] - sum_val) / A[i, i]
        
        # 检查收敛
        if np.linalg.norm(x_new - x, np.inf) < tol:
            return x_new, iter_count + 1
        
        x = x_new.copy()
    
    return x, max_iter


def gauss_seidel(A, b, x0=None, max_iter=1000, tol=1e-6):
    """
    高斯-赛德尔迭代法
    
    参数:
        A: 系数矩阵
        b: 右端向量
        x0: 初始猜测
        max_iter: 最大迭代次数
        tol: 收敛容差
    返回:
        解向量, 迭代次数
    """
    n = len(b)
    if x0 is None:
        x = np.zeros(n)
    else:
        x = x0.copy()
    
    for iter_count in range(max_iter):
        x_old = x.copy()
        
        for i in range(n):
            sum_val = np.dot(A[i, :i], x[:i]) + np.dot(A[i, i+1:], x[i+1:])
            x[i] = (b[i] - sum_val) / A[i, i]
        
        # 检查收敛
        if np.linalg.norm(x - x_old, np.inf) < tol:
            return x, iter_count + 1
    
    return x, max_iter


def sor_iteration(A, b, omega=1.5, x0=None, max_iter=1000, tol=1e-6):
    """
    超松弛迭代法（SOR）
    
    参数:
        A: 系数矩阵
        b: 右端向量
        omega: 松弛因子
        x0: 初始猜测
        max_iter: 最大迭代次数
        tol: 收敛容差
    返回:
        解向量, 迭代次数
    """
    n = len(b)
    if x0 is None:
        x = np.zeros(n)
    else:
        x = x0.copy()
    
    for iter_count in range(max_iter):
        x_old = x.copy()
        
        for i in range(n):
            sum_val = np.dot(A[i, :i], x[:i]) + np.dot(A[i, i+1:], x[i+1:])
            x[i] = (1 - omega) * x[i] + omega * (b[i] - sum_val) / A[i, i]
        
        # 检查收敛
        if np.linalg.norm(x - x_old, np.inf) < tol:
            return x, iter_count + 1
    
    return x, max_iter
