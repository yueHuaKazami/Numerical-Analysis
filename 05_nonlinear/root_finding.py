"""
非线性方程求根 - 多种方法比较
演示：二分法、牛顿法、割线法求解非线性方程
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
from utils.nonlinear import (bisection_method, newton_method, secant_method,
                              fixed_point_iteration, aitken_acceleration)


def equation1(x):
    """方程1: x^3 - 2x - 5 = 0"""
    return x**3 - 2*x - 5


def equation1_derivative(x):
    """方程1的导数"""
    return 3*x**2 - 2


def equation2(x):
    """方程2: e^x - 3x = 0"""
    return np.exp(x) - 3*x


def equation2_derivative(x):
    """方程2的导数"""
    return np.exp(x) - 3


def main():
    """主函数"""
    print("=" * 60)
    print("非线性方程求根 - 多种方法比较")
    print("=" * 60)
    
    # 方程1: x^3 - 2x - 5 = 0
    print("\n方程1: x^3 - 2x - 5 = 0")
    print("-" * 60)
    
    # 二分法
    print("\n1. 二分法")
    root_bisect, iter_bisect = bisection_method(equation1, 2, 3, tol=1e-6)
    print(f"   根: x = {root_bisect:.8f}")
    print(f"   迭代次数: {iter_bisect}")
    print(f"   验证: f(x) = {equation1(root_bisect):.2e}")
    
    # 牛顿法
    print("\n2. 牛顿法")
    root_newton, iter_newton = newton_method(equation1, equation1_derivative, 2.5, tol=1e-6)
    print(f"   根: x = {root_newton:.8f}")
    print(f"   迭代次数: {iter_newton}")
    print(f"   验证: f(x) = {equation1(root_newton):.2e}")
    
    # 割线法
    print("\n3. 割线法")
    root_secant, iter_secant = secant_method(equation1, 2, 3, tol=1e-6)
    print(f"   根: x = {root_secant:.8f}")
    print(f"   迭代次数: {iter_secant}")
    print(f"   验证: f(x) = {equation1(root_secant):.2e}")
    
    # 方程2: e^x - 3x = 0
    print("\n\n方程2: e^x - 3x = 0")
    print("-" * 60)
    
    # 二分法
    print("\n1. 二分法")
    root_bisect2, iter_bisect2 = bisection_method(equation2, 0, 1, tol=1e-6)
    print(f"   根: x = {root_bisect2:.8f}")
    print(f"   迭代次数: {iter_bisect2}")
    print(f"   验证: f(x) = {equation2(root_bisect2):.2e}")
    
    # 牛顿法
    print("\n2. 牛顿法")
    root_newton2, iter_newton2 = newton_method(equation2, equation2_derivative, 0.5, tol=1e-6)
    print(f"   根: x = {root_newton2:.8f}")
    print(f"   迭代次数: {iter_newton2}")
    print(f"   验证: f(x) = {equation2(root_newton2):.2e}")
    
    # 可视化
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 方程1的图像
    ax1 = axes[0, 0]
    x1 = np.linspace(1, 3, 200)
    y1 = equation1(x1)
    ax1.plot(x1, y1, 'b-', linewidth=2, label='f(x) = x^3 - 2x - 5')
    ax1.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax1.axvline(x=root_newton, color='r', linestyle='--', alpha=0.5, label=f'根 x={root_newton:.4f}')
    ax1.scatter([root_newton], [0], color='red', s=100, zorder=5)
    ax1.set_xlabel('x', fontsize=11)
    ax1.set_ylabel('f(x)', fontsize=11)
    ax1.set_title('方程1: x^3 - 2x - 5 = 0', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # 方程1的收敛速度比较
    ax2 = axes[0, 1]
    methods1 = ['二分法', '牛顿法', '割线法']
    iters1 = [iter_bisect, iter_newton, iter_secant]
    colors1 = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    bars1 = ax2.bar(methods1, iters1, color=colors1, alpha=0.8)
    ax2.set_ylabel('迭代次数', fontsize=11)
    ax2.set_title('方程1 - 收敛速度比较', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    for bar, iter_count in zip(bars1, iters1):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{iter_count}', ha='center', va='bottom', fontsize=10)
    
    # 方程2的图像
    ax3 = axes[1, 0]
    x2 = np.linspace(-0.5, 2, 200)
    y2 = equation2(x2)
    ax3.plot(x2, y2, 'g-', linewidth=2, label='f(x) = e^x - 3x')
    ax3.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax3.axvline(x=root_newton2, color='r', linestyle='--', alpha=0.5, label=f'根 x={root_newton2:.4f}')
    ax3.scatter([root_newton2], [0], color='red', s=100, zorder=5)
    ax3.set_xlabel('x', fontsize=11)
    ax3.set_ylabel('f(x)', fontsize=11)
    ax3.set_title('方程2: e^x - 3x = 0', fontsize=12, fontweight='bold')
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(-5, 5)
    
    # 方程2的收敛速度比较
    ax4 = axes[1, 1]
    methods2 = ['二分法', '牛顿法']
    iters2 = [iter_bisect2, iter_newton2]
    colors2 = ['#FF6B6B', '#4ECDC4']
    bars2 = ax4.bar(methods2, iters2, color=colors2, alpha=0.8)
    ax4.set_ylabel('迭代次数', fontsize=11)
    ax4.set_title('方程2 - 收敛速度比较', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    
    for bar, iter_count in zip(bars2, iters2):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{iter_count}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    # 保存图片到当前目录
    save_path = 'root_finding_result.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n结果已保存到: {os.path.abspath(save_path)}")
    plt.show()
    
    print("\n" + "=" * 60)
    print("方法比较总结")
    print("=" * 60)
    print("1. 二分法：稳定可靠，但收敛较慢（线性收敛）")
    print("2. 牛顿法：收敛最快（二次收敛），但需要导数")
    print("3. 割线法：不需要导数，收敛速度介于两者之间")


if __name__ == "__main__":
    main()
