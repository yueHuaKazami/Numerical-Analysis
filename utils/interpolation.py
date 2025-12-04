"""插值算法实现"""

import numpy as np


def lagrange_interpolation(x_data, y_data, x):
    """
    拉格朗日插值法
    
    参数:
        x_data: 已知数据点的x坐标
        y_data: 已知数据点的y坐标
        x: 需要插值的点
    返回:
        插值结果
    """
    n = len(x_data)
    result = 0.0
    
    for i in range(n):
        # 计算拉格朗日基函数
        term = y_data[i]
        for j in range(n):
            if i != j:
                term *= (x - x_data[j]) / (x_data[i] - x_data[j])
        result += term
    
    return result


def newton_divided_difference(x_data, y_data):
    """
    计算牛顿插值的差商表
    
    参数:
        x_data: 已知数据点的x坐标
        y_data: 已知数据点的y坐标
    返回:
        差商表
    """
    n = len(x_data)
    table = np.zeros((n, n))
    table[:, 0] = y_data
    
    for j in range(1, n):
        for i in range(n - j):
            table[i, j] = (table[i+1, j-1] - table[i, j-1]) / (x_data[i+j] - x_data[i])
    
    return table


def newton_interpolation(x_data, y_data, x):
    """
    牛顿插值法
    
    参数:
        x_data: 已知数据点的x坐标
        y_data: 已知数据点的y坐标
        x: 需要插值的点
    返回:
        插值结果
    """
    table = newton_divided_difference(x_data, y_data)
    n = len(x_data)
    result = table[0, 0]
    
    for i in range(1, n):
        term = table[0, i]
        for j in range(i):
            term *= (x - x_data[j])
        result += term
    
    return result


def hermite_interpolation(x_data, y_data, dy_data, x):
    """
    埃尔米特插值法（考虑导数信息）
    
    参数:
        x_data: 已知数据点的x坐标
        y_data: 已知数据点的y坐标
        dy_data: 已知数据点的导数值
        x: 需要插值的点
    返回:
        插值结果
    """
    n = len(x_data)
    result = 0.0
    
    for i in range(n):
        # 计算拉格朗日基函数及其导数
        L_i = 1.0
        dL_i = 0.0
        
        for j in range(n):
            if i != j:
                L_i *= (x - x_data[j]) / (x_data[i] - x_data[j])
                
                # 计算导数
                temp = 1.0 / (x_data[i] - x_data[j])
                for k in range(n):
                    if k != i and k != j:
                        temp *= (x - x_data[k]) / (x_data[i] - x_data[k])
                dL_i += temp
        
        # 埃尔米特基函数
        H_i = (1 - 2 * (x - x_data[i]) * dL_i) * L_i ** 2
        K_i = (x - x_data[i]) * L_i ** 2
        
        result += y_data[i] * H_i + dy_data[i] * K_i
    
    return result
