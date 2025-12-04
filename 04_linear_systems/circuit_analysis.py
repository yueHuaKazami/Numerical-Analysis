"""
电路分析应用 - 使用线性方程组求解
演示：使用不同方法求解电路节点电压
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
from utils.linear_solver import (gaussian_elimination, jacobi_iteration, 
                                  gauss_seidel, sor_iteration)


def create_circuit_equations():
    """
    创建电路方程
    
    电路描述：
    - 5个节点（V1, V2, V3, V4, V5）
    - 使用基尔霍夫电流定律（KCL）
    - 电阻网络
    
    返回:
        系数矩阵A, 右端向量b
    """
    # 系数矩阵（电导矩阵）
    A = np.array([
        [3.0, -1.0, -1.0, 0.0, 0.0],
        [-1.0, 4.0, -1.0, -1.0, 0.0],
        [-1.0, -1.0, 4.0, 0.0, -1.0],
        [0.0, -1.0, 0.0, 3.0, -1.0],
        [0.0, 0.0, -1.0, -1.0, 3.0]
    ])
    
    # 右端向量（电流源）
    b = np.array([10.0, 0.0, 0.0, 5.0, 0.0])
    
    return A, b


def main():
    """主函数"""
    print("=" * 60)
    print("电路分析应用 - 线性方程组求解")
    print("=" * 60)
    
    # 创建电路方程
    A, b = create_circuit_equations()
    
    print("\n电路描述:")
    print("- 5个节点的电阻网络")
    print("- 节点1有10A电流注入")
    print("- 节点4有5A电流注入")
    print("\n电导矩阵 A:")
    print(A)
    print("\n电流向量 b:")
    print(b)
    
    # 方法1: 高斯消元法（直接法）
    print("\n" + "=" * 60)
    print("方法1: 高斯消元法（直接法）")
    print("=" * 60)
    x_gauss = gaussian_elimination(A, b)
    print("节点电压 (V):")
    for i, v in enumerate(x_gauss, 1):
        print(f"  V{i} = {v:.6f} V")
    
    # 验证解
    residual = np.linalg.norm(A @ x_gauss - b)
    print(f"残差: {residual:.2e}")
    
    # 方法2: 雅可比迭代法
    print("\n" + "=" * 60)
    print("方法2: 雅可比迭代法")
    print("=" * 60)
    x_jacobi, iter_jacobi = jacobi_iteration(A, b, tol=1e-6)
    print(f"迭代次数: {iter_jacobi}")
    print("节点电压 (V):")
    for i, v in enumerate(x_jacobi, 1):
        print(f"  V{i} = {v:.6f} V")
    
    error_jacobi = np.linalg.norm(x_jacobi - x_gauss)
    print(f"与直接法的误差: {error_jacobi:.2e}")
    
    # 方法3: 高斯-赛德尔迭代法
    print("\n" + "=" * 60)
    print("方法3: 高斯-赛德尔迭代法")
    print("=" * 60)
    x_gs, iter_gs = gauss_seidel(A, b, tol=1e-6)
    print(f"迭代次数: {iter_gs}")
    print("节点电压 (V):")
    for i, v in enumerate(x_gs, 1):
        print(f"  V{i} = {v:.6f} V")
    
    error_gs = np.linalg.norm(x_gs - x_gauss)
    print(f"与直接法的误差: {error_gs:.2e}")
    
    # 方法4: SOR迭代法
    print("\n" + "=" * 60)
    print("方法4: 超松弛迭代法（SOR, ω=1.2）")
    print("=" * 60)
    x_sor, iter_sor = sor_iteration(A, b, omega=1.2, tol=1e-6)
    print(f"迭代次数: {iter_sor}")
    print("节点电压 (V):")
    for i, v in enumerate(x_sor, 1):
        print(f"  V{i} = {v:.6f} V")
    
    error_sor = np.linalg.norm(x_sor - x_gauss)
    print(f"与直接法的误差: {error_sor:.2e}")
    
    # 比较不同方法的收敛速度
    print("\n" + "=" * 60)
    print("方法比较")
    print("=" * 60)
    print(f"{'方法':<20} {'迭代次数':<15} {'误差':<15}")
    print("-" * 50)
    print(f"{'高斯消元':<20} {'N/A':<15} {'0.00e+00':<15}")
    print(f"{'雅可比':<20} {iter_jacobi:<15} {error_jacobi:<15.2e}")
    print(f"{'高斯-赛德尔':<20} {iter_gs:<15} {error_gs:<15.2e}")
    print(f"{'SOR (ω=1.2)':<20} {iter_sor:<15} {error_sor:<15.2e}")
    
    # 可视化结果
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # 节点电压柱状图
    nodes = [f'V{i}' for i in range(1, 6)]
    x_pos = np.arange(len(nodes))
    
    ax1.bar(x_pos, x_gauss, color='steelblue', alpha=0.8)
    ax1.set_xlabel('节点', fontsize=12)
    ax1.set_ylabel('电压 (V)', fontsize=12)
    ax1.set_title('各节点电压', fontsize=14, fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(nodes)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 迭代次数比较
    methods = ['雅可比', '高斯-赛德尔', 'SOR']
    iterations = [iter_jacobi, iter_gs, iter_sor]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    ax2.bar(methods, iterations, color=colors, alpha=0.8)
    ax2.set_ylabel('迭代次数', fontsize=12)
    ax2.set_title('不同迭代法的收敛速度', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    # 保存图片到当前目录
    save_path = 'circuit_analysis_result.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n结果已保存到: {os.path.abspath(save_path)}")
    plt.show()


if __name__ == "__main__":
    main()
