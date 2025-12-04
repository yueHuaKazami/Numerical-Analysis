"""
数据拟合应用 - 最小二乘法
演示：使用多项式拟合实验数据
"""

import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # 使用 TkAgg 后端，避免 Qt 问题
import matplotlib.pyplot as plt
import os

# 配置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def least_squares_polynomial(x_data, y_data, degree):
    """
    最小二乘多项式拟合
    
    参数:
        x_data: 数据点x坐标
        y_data: 数据点y坐标
        degree: 多项式次数
    返回:
        多项式系数
    """
    # 构造范德蒙德矩阵
    A = np.vander(x_data, degree + 1, increasing=True)
    
    # 求解正规方程 A^T A c = A^T y
    coeffs = np.linalg.solve(A.T @ A, A.T @ y_data)
    
    return coeffs


def evaluate_polynomial(coeffs, x):
    """计算多项式的值"""
    result = 0
    for i, c in enumerate(coeffs):
        result += c * x**i
    return result


def main():
    """主函数"""
    print("=" * 60)
    print("数据拟合应用 - 最小二乘法")
    print("=" * 60)
    
    # 模拟实验数据（带噪声）
    np.random.seed(42)
    x_data = np.linspace(0, 10, 15)
    # 真实函数: y = 2 + 3x - 0.5x^2
    y_true = 2 + 3*x_data - 0.5*x_data**2
    # 添加噪声
    noise = np.random.normal(0, 2, len(x_data))
    y_data = y_true + noise
    
    print("\n实验数据:")
    print(f"数据点数: {len(x_data)}")
    print(f"x范围: [{x_data[0]:.1f}, {x_data[-1]:.1f}]")
    
    # 使用不同次数的多项式拟合
    degrees = [1, 2, 3, 5]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    x_plot = np.linspace(0, 10, 200)
    
    for idx, degree in enumerate(degrees):
        print(f"\n{'='*60}")
        print(f"多项式拟合 - 次数 {degree}")
        print(f"{'='*60}")
        
        # 拟合
        coeffs = least_squares_polynomial(x_data, y_data, degree)
        
        print("多项式系数:")
        for i, c in enumerate(coeffs):
            print(f"  a{i} = {c:.6f}")
        
        # 计算拟合值
        y_fit = np.array([evaluate_polynomial(coeffs, x) for x in x_plot])
        y_fit_data = np.array([evaluate_polynomial(coeffs, x) for x in x_data])
        
        # 计算误差
        residuals = y_data - y_fit_data
        rss = np.sum(residuals**2)  # 残差平方和
        rmse = np.sqrt(np.mean(residuals**2))  # 均方根误差
        
        print(f"残差平方和 (RSS): {rss:.4f}")
        print(f"均方根误差 (RMSE): {rmse:.4f}")
        
        # 绘图
        ax = axes[idx]
        ax.plot(x_plot, y_fit, 'r-', linewidth=2, label=f'{degree}次多项式拟合')
        ax.scatter(x_data, y_data, s=50, alpha=0.6, label='实验数据')
        ax.plot(x_data, y_true, 'g--', linewidth=1.5, alpha=0.7, label='真实函数')
        
        ax.set_xlabel('x', fontsize=11)
        ax.set_ylabel('y', fontsize=11)
        ax.set_title(f'{degree}次多项式拟合\nRMSE = {rmse:.4f}', 
                    fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图片到当前目录
    save_path = 'data_fitting_result.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n结果已保存到: {os.path.abspath(save_path)}")
    plt.show()
    
    print("\n" + "=" * 60)
    print("拟合分析")
    print("=" * 60)
    print("1. 1次多项式（线性）：欠拟合，无法捕捉数据的曲线特征")
    print("2. 2次多项式：最佳拟合，与真实函数一致")
    print("3. 3次和5次多项式：过拟合，在数据点之间产生不必要的振荡")


if __name__ == "__main__":
    main()
