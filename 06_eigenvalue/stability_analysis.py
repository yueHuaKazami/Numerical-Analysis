"""
系统稳定性分析 - 使用特征值方法
演示：分析动力系统的稳定性
"""

import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # 使用 TkAgg 后端，避免 Qt 问题
import matplotlib.pyplot as plt
import sys
import os

# 配置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

sys.path.append('..')
from utils.eigenvalue import power_method, inverse_power_method, qr_algorithm


def create_system_matrix(case='stable'):
    """
    创建系统矩阵
    
    参数:
        case: 'stable' (稳定), 'unstable' (不稳定), 'critical' (临界)
    返回:
        系统矩阵
    """
    if case == 'stable':
        # 稳定系统：所有特征值实部为负
        A = np.array([
            [-2.0, 1.0, 0.0],
            [0.0, -3.0, 1.0],
            [0.0, 0.0, -1.0]
        ])
    elif case == 'unstable':
        # 不稳定系统：至少一个特征值实部为正
        A = np.array([
            [2.0, 1.0, 0.0],
            [0.0, -1.0, 1.0],
            [0.0, 0.0, -0.5]
        ])
    else:  # critical
        # 临界稳定：特征值实部为零
        A = np.array([
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, -0.1]
        ])
    
    return A


def analyze_stability(A, system_name):
    """分析系统稳定性"""
    print(f"\n{'='*60}")
    print(f"{system_name}")
    print(f"{'='*60}")
    
    print("\n系统矩阵 A:")
    print(A)
    
    # 使用幂法求最大特征值
    print("\n使用幂法求最大特征值...")
    lambda_max, v_max = power_method(A)
    print(f"最大特征值: {lambda_max:.6f}")
    print(f"对应特征向量: {v_max}")
    
    # 使用反幂法求最小特征值
    print("\n使用反幂法求最小特征值...")
    lambda_min, v_min = inverse_power_method(A)
    print(f"最小特征值: {lambda_min:.6f}")
    print(f"对应特征向量: {v_min}")
    
    # 使用QR算法求所有特征值
    print("\n使用QR算法求所有特征值...")
    eigenvalues = qr_algorithm(A)
    print("所有特征值:")
    for i, lam in enumerate(eigenvalues, 1):
        print(f"  λ{i} = {lam:.6f}")
    
    # 判断稳定性
    print("\n稳定性分析:")
    if np.all(eigenvalues < 0):
        print("✓ 系统稳定（所有特征值为负）")
        stability = "稳定"
    elif np.any(eigenvalues > 0):
        print("✗ 系统不稳定（存在正特征值）")
        stability = "不稳定"
    else:
        print("⚠ 系统临界稳定")
        stability = "临界"
    
    return eigenvalues, stability


def simulate_system_response(A, x0, t_max=10, dt=0.01):
    """
    模拟系统响应
    
    参数:
        A: 系统矩阵
        x0: 初始状态
        t_max: 最大时间
        dt: 时间步长
    返回:
        时间数组, 状态轨迹
    """
    n = A.shape[0]
    steps = int(t_max / dt)
    t = np.linspace(0, t_max, steps)
    x = np.zeros((steps, n))
    x[0] = x0
    
    # 使用欧拉法求解 dx/dt = Ax
    for i in range(1, steps):
        x[i] = x[i-1] + dt * (A @ x[i-1])
    
    return t, x


def main():
    """主函数"""
    print("=" * 60)
    print("系统稳定性分析 - 特征值方法")
    print("=" * 60)
    
    # 分析三种不同的系统
    cases = ['stable', 'unstable', 'critical']
    names = ['稳定系统', '不稳定系统', '临界稳定系统']
    
    results = {}
    
    for case, name in zip(cases, names):
        A = create_system_matrix(case)
        eigenvalues, stability = analyze_stability(A, name)
        results[case] = {'A': A, 'eigenvalues': eigenvalues, 'stability': stability}
    
    # 可视化结果
    fig = plt.figure(figsize=(15, 10))
    
    # 初始状态
    x0 = np.array([1.0, 0.5, 0.2])
    
    for idx, (case, name) in enumerate(zip(cases, names), 1):
        A = results[case]['A']
        eigenvalues = results[case]['eigenvalues']
        stability = results[case]['stability']
        
        # 系统响应
        ax1 = plt.subplot(3, 2, 2*idx-1)
        t, x = simulate_system_response(A, x0, t_max=5)
        
        ax1.plot(t, x[:, 0], label='x1(t)', linewidth=2)
        ax1.plot(t, x[:, 1], label='x2(t)', linewidth=2)
        ax1.plot(t, x[:, 2], label='x3(t)', linewidth=2)
        ax1.set_xlabel('时间 t', fontsize=10)
        ax1.set_ylabel('状态变量', fontsize=10)
        ax1.set_title(f'{name} - 时间响应', fontsize=11, fontweight='bold')
        ax1.legend(fontsize=9)
        ax1.grid(True, alpha=0.3)
        
        # 特征值分布
        ax2 = plt.subplot(3, 2, 2*idx)
        ax2.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        ax2.axvline(x=0, color='k', linestyle='--', alpha=0.3)
        ax2.scatter(eigenvalues, np.zeros_like(eigenvalues), 
                   s=200, c='red', marker='x', linewidths=3)
        
        for i, lam in enumerate(eigenvalues):
            ax2.annotate(f'lambda{i+1}={lam:.2f}', 
                        xy=(lam, 0), xytext=(lam, 0.1),
                        fontsize=9, ha='center')
        
        ax2.set_xlabel('实部', fontsize=10)
        ax2.set_ylabel('虚部', fontsize=10)
        ax2.set_title(f'{name} - 特征值分布\n状态: {stability}', 
                     fontsize=11, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(-0.5, 0.5)
    
    plt.tight_layout()
    
    # 保存图片到当前目录
    save_path = 'stability_analysis_result.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n结果已保存到: {os.path.abspath(save_path)}")
    plt.show()
    
    print("\n" + "=" * 60)
    print("总结")
    print("=" * 60)
    print("稳定性判据：")
    print("1. 稳定系统：所有特征值实部 < 0")
    print("2. 不稳定系统：至少一个特征值实部 > 0")
    print("3. 临界稳定：特征值实部 = 0")


if __name__ == "__main__":
    main()
