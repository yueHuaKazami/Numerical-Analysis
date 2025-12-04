"""非线性方程求解"""

import numpy as np


def bisection_method(f, a, b, tol=1e-6, max_iter=100):
    """
    二分法求根
    
    参数:
        f: 函数
        a: 区间左端点
        b: 区间右端点
        tol: 收敛容差
        max_iter: 最大迭代次数
    返回:
        根, 迭代次数
    """
    if f(a) * f(b) > 0:
        raise ValueError("f(a) and f(b) must have opposite signs")
    
    for i in range(max_iter):
        c = (a + b) / 2
        
        if abs(f(c)) < tol or (b - a) / 2 < tol:
            return c, i + 1
        
        if f(a) * f(c) < 0:
            b = c
        else:
            a = c
    
    return (a + b) / 2, max_iter


def newton_method(f, df, x0, tol=1e-6, max_iter=100):
    """
    牛顿法求根
    
    参数:
        f: 函数
        df: 函数的导数
        x0: 初始猜测
        tol: 收敛容差
        max_iter: 最大迭代次数
    返回:
        根, 迭代次数
    """
    x = x0
    
    for i in range(max_iter):
        fx = f(x)
        
        if abs(fx) < tol:
            return x, i + 1
        
        dfx = df(x)
        if abs(dfx) < 1e-12:
            raise ValueError("Derivative too small")
        
        x = x - fx / dfx
    
    return x, max_iter


def secant_method(f, x0, x1, tol=1e-6, max_iter=100):
    """
    割线法求根
    
    参数:
        f: 函数
        x0: 第一个初始点
        x1: 第二个初始点
        tol: 收敛容差
        max_iter: 最大迭代次数
    返回:
        根, 迭代次数
    """
    for i in range(max_iter):
        f0 = f(x0)
        f1 = f(x1)
        
        if abs(f1) < tol:
            return x1, i + 1
        
        if abs(f1 - f0) < 1e-12:
            raise ValueError("Division by zero")
        
        x_new = x1 - f1 * (x1 - x0) / (f1 - f0)
        
        x0, x1 = x1, x_new
    
    return x1, max_iter


def fixed_point_iteration(g, x0, tol=1e-6, max_iter=100):
    """
    不动点迭代法
    
    参数:
        g: 迭代函数 x = g(x)
        x0: 初始猜测
        tol: 收敛容差
        max_iter: 最大迭代次数
    返回:
        不动点, 迭代次数
    """
    x = x0
    
    for i in range(max_iter):
        x_new = g(x)
        
        if abs(x_new - x) < tol:
            return x_new, i + 1
        
        x = x_new
    
    return x, max_iter


def aitken_acceleration(g, x0, tol=1e-6, max_iter=100):
    """
    艾特肯加速法
    
    参数:
        g: 迭代函数
        x0: 初始猜测
        tol: 收敛容差
        max_iter: 最大迭代次数
    返回:
        不动点, 迭代次数
    """
    x = x0
    
    for i in range(max_iter):
        x1 = g(x)
        x2 = g(x1)
        
        # 艾特肯公式
        denominator = x2 - 2 * x1 + x
        if abs(denominator) < 1e-12:
            x_new = x2
        else:
            x_new = x - (x1 - x) ** 2 / denominator
        
        if abs(x_new - x) < tol:
            return x_new, i + 1
        
        x = x_new
    
    return x, max_iter
