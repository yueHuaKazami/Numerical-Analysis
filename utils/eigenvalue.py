"""特征值和特征向量求解"""

import numpy as np


def power_method(A, max_iter=1000, tol=1e-6):
    """
    幂法求最大特征值和对应特征向量
    
    参数:
        A: 矩阵
        max_iter: 最大迭代次数
        tol: 收敛容差
    返回:
        最大特征值, 对应特征向量
    """
    n = A.shape[0]
    # 初始向量
    v = np.random.rand(n)
    v = v / np.linalg.norm(v)
    
    lambda_old = 0
    
    for _ in range(max_iter):
        # v_{k+1} = A * v_k
        v_new = A @ v
        
        # 归一化
        v_new = v_new / np.linalg.norm(v_new)
        
        # 计算特征值（瑞利商）
        lambda_new = v_new @ (A @ v_new)
        
        # 检查收敛
        if abs(lambda_new - lambda_old) < tol:
            return lambda_new, v_new
        
        lambda_old = lambda_new
        v = v_new
    
    return lambda_new, v


def inverse_power_method(A, max_iter=1000, tol=1e-6):
    """
    反幂法求最小特征值和对应特征向量
    
    参数:
        A: 矩阵
        max_iter: 最大迭代次数
        tol: 收敛容差
    返回:
        最小特征值, 对应特征向量
    """
    n = A.shape[0]
    # 初始向量
    v = np.random.rand(n)
    v = v / np.linalg.norm(v)
    
    lambda_old = 0
    
    for _ in range(max_iter):
        # 解线性方程组 A * v_{k+1} = v_k
        v_new = np.linalg.solve(A, v)
        
        # 归一化
        v_new = v_new / np.linalg.norm(v_new)
        
        # 计算特征值
        lambda_new = v_new @ (A @ v_new)
        
        # 检查收敛
        if abs(lambda_new - lambda_old) < tol:
            return lambda_new, v_new
        
        lambda_old = lambda_new
        v = v_new
    
    return lambda_new, v


def shifted_inverse_power_method(A, mu, max_iter=1000, tol=1e-6):
    """
    位移反幂法求接近mu的特征值
    
    参数:
        A: 矩阵
        mu: 位移参数
        max_iter: 最大迭代次数
        tol: 收敛容差
    返回:
        特征值, 对应特征向量
    """
    n = A.shape[0]
    A_shifted = A - mu * np.eye(n)
    
    # 初始向量
    v = np.random.rand(n)
    v = v / np.linalg.norm(v)
    
    lambda_old = 0
    
    for _ in range(max_iter):
        # 解线性方程组 (A - mu*I) * v_{k+1} = v_k
        v_new = np.linalg.solve(A_shifted, v)
        
        # 归一化
        v_new = v_new / np.linalg.norm(v_new)
        
        # 计算特征值
        lambda_shifted = v_new @ (A_shifted @ v_new)
        lambda_new = lambda_shifted + mu
        
        # 检查收敛
        if abs(lambda_new - lambda_old) < tol:
            return lambda_new, v_new
        
        lambda_old = lambda_new
        v = v_new
    
    return lambda_new, v


def qr_algorithm(A, max_iter=1000, tol=1e-6):
    """
    QR算法求所有特征值
    
    参数:
        A: 矩阵
        max_iter: 最大迭代次数
        tol: 收敛容差
    返回:
        特征值数组
    """
    Ak = A.copy()
    
    for _ in range(max_iter):
        # QR分解
        Q, R = np.linalg.qr(Ak)
        
        # 更新矩阵
        Ak_new = R @ Q
        
        # 检查收敛（检查下三角元素）
        if np.max(np.abs(np.tril(Ak_new, -1))) < tol:
            return np.diag(Ak_new)
        
        Ak = Ak_new
    
    return np.diag(Ak)


def rayleigh_quotient_iteration(A, x0=None, max_iter=1000, tol=1e-10):
    """
    瑞利商迭代法（收敛速度快）
    
    参数:
        A: 矩阵
        x0: 初始向量
        max_iter: 最大迭代次数
        tol: 收敛容差
    返回:
        特征值, 对应特征向量
    """
    n = A.shape[0]
    
    if x0 is None:
        v = np.random.rand(n)
    else:
        v = x0.copy()
    
    v = v / np.linalg.norm(v)
    
    # 初始瑞利商
    lambda_k = v @ (A @ v)
    
    for _ in range(max_iter):
        # 解线性方程组 (A - lambda_k * I) * v_{k+1} = v_k
        try:
            v_new = np.linalg.solve(A - lambda_k * np.eye(n), v)
        except np.linalg.LinAlgError:
            # 如果矩阵奇异，说明已经找到特征值
            return lambda_k, v
        
        # 归一化
        v_new = v_new / np.linalg.norm(v_new)
        
        # 更新瑞利商
        lambda_new = v_new @ (A @ v_new)
        
        # 检查收敛
        if abs(lambda_new - lambda_k) < tol:
            return lambda_new, v_new
        
        lambda_k = lambda_new
        v = v_new
    
    return lambda_k, v
