"""数值积分方法"""

import numpy as np


def trapezoidal_rule(f, a, b, n):
    """
    梯形公式
    
    参数:
        f: 被积函数
        a: 积分下限
        b: 积分上限
        n: 子区间数
    返回:
        积分近似值
    """
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)
    
    result = (y[0] + y[-1]) / 2 + np.sum(y[1:-1])
    result *= h
    
    return result


def simpson_rule(f, a, b, n):
    """
    辛普森公式（抛物线法）
    
    参数:
        f: 被积函数
        a: 积分下限
        b: 积分上限
        n: 子区间数（必须为偶数）
    返回:
        积分近似值
    """
    if n % 2 != 0:
        n += 1
    
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)
    
    result = y[0] + y[-1]
    result += 4 * np.sum(y[1:-1:2])  # 奇数项
    result += 2 * np.sum(y[2:-1:2])  # 偶数项
    result *= h / 3
    
    return result


def romberg_integration(f, a, b, tol=1e-6, max_iter=10):
    """
    龙贝格积分法
    
    参数:
        f: 被积函数
        a: 积分下限
        b: 积分上限
        tol: 收敛容差
        max_iter: 最大迭代次数
    返回:
        积分近似值
    """
    R = np.zeros((max_iter, max_iter))
    
    # 第一列：梯形公式
    R[0, 0] = (b - a) * (f(a) + f(b)) / 2
    
    for i in range(1, max_iter):
        # 计算梯形公式
        h = (b - a) / (2 ** i)
        sum_val = 0
        for k in range(1, 2 ** i, 2):
            sum_val += f(a + k * h)
        R[i, 0] = R[i-1, 0] / 2 + h * sum_val
        
        # 外推
        for j in range(1, i + 1):
            R[i, j] = (4 ** j * R[i, j-1] - R[i-1, j-1]) / (4 ** j - 1)
        
        # 检查收敛
        if i > 0 and abs(R[i, i] - R[i-1, i-1]) < tol:
            return R[i, i]
    
    return R[max_iter-1, max_iter-1]


def gaussian_quadrature(f, a, b, n=5):
    """
    高斯求积公式
    
    参数:
        f: 被积函数
        a: 积分下限
        b: 积分上限
        n: 节点数（2-5）
    返回:
        积分近似值
    """
    # 高斯-勒让德节点和权重
    nodes_weights = {
        2: ([-0.5773502692, 0.5773502692], [1.0, 1.0]),
        3: ([-0.7745966692, 0.0, 0.7745966692], [0.5555555556, 0.8888888889, 0.5555555556]),
        4: ([-0.8611363116, -0.3399810436, 0.3399810436, 0.8611363116],
            [0.3478548451, 0.6521451549, 0.6521451549, 0.3478548451]),
        5: ([-0.9061798459, -0.5384693101, 0.0, 0.5384693101, 0.9061798459],
            [0.2369268850, 0.4786286705, 0.5688888889, 0.4786286705, 0.2369268850])
    }
    
    nodes, weights = nodes_weights[n]
    
    # 变换到[a, b]区间
    result = 0
    for xi, wi in zip(nodes, weights):
        x = ((b - a) * xi + (b + a)) / 2
        result += wi * f(x)
    
    result *= (b - a) / 2
    return result


def numerical_derivative(f, x, h=1e-5, method='central'):
    """
    数值微分
    
    参数:
        f: 函数
        x: 求导点
        h: 步长
        method: 'forward', 'backward', 'central'
    返回:
        导数近似值
    """
    if method == 'forward':
        return (f(x + h) - f(x)) / h
    elif method == 'backward':
        return (f(x) - f(x - h)) / h
    elif method == 'central':
        return (f(x + h) - f(x - h)) / (2 * h)
    else:
        raise ValueError("Unknown method")
