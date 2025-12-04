"""
物理运动模拟 - 使用数值积分
演示：计算变力作用下物体的运动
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
from utils.integration import (trapezoidal_rule, simpson_rule, 
                                romberg_integration, gaussian_quadrature)


def force_function(t):
    """
    变力函数 F(t) = 10*sin(t) + 5
    
    参数:
        t: 时间
    返回:
        力的大小
    """
    return 10 * np.sin(t) + 5


def main():
    """主函数"""
    print("=" * 60)
    print("物理运动模拟 - 数值积分应用")
    print("=" * 60)
    
    # 物理参数
    mass = 2.0  # 质量 (kg)
    t_start = 0.0
    t_end = 10.0
    
    print(f"\n物理场景:")
    print(f"质量: {mass} kg")
    print(f"作用力: F(t) = 10*sin(t) + 5 N")
    print(f"时间范围: {t_start} - {t_end} 秒")
    print(f"初始速度: 0 m/s")
    
    # 计算冲量 I = ∫F(t)dt
    print("\n" + "=" * 60)
    print("计算冲量（使用不同数值积分方法）")
    print("=" * 60)
    
    n_intervals = 100
    
    # 方法1: 梯形公式
    impulse_trap = trapezoidal_rule(force_function, t_start, t_end, n_intervals)
    print(f"梯形公式 (n={n_intervals}): I = {impulse_trap:.6f} N·s")
    
    # 方法2: 辛普森公式
    impulse_simp = simpson_rule(force_function, t_start, t_end, n_intervals)
    print(f"辛普森公式 (n={n_intervals}): I = {impulse_simp:.6f} N·s")
    
    # 方法3: 龙贝格积分
    impulse_romb = romberg_integration(force_function, t_start, t_end, tol=1e-8)
    print(f"龙贝格积分: I = {impulse_romb:.6f} N·s")
    
    # 方法4: 高斯求积
    impulse_gauss = gaussian_quadrature(force_function, t_start, t_end, n=5)
    print(f"高斯求积 (5点): I = {impulse_gauss:.6f} N·s")
    
    # 解析解（用于验证）
    # I = ∫(10*sin(t) + 5)dt = -10*cos(t) + 5t
    impulse_exact = -10 * np.cos(t_end) + 5 * t_end - (-10 * np.cos(t_start) + 5 * t_start)
    print(f"\n解析解: I = {impulse_exact:.6f} N·s")
    
    # 计算误差
    print("\n误差分析:")
    print(f"梯形公式误差: {abs(impulse_trap - impulse_exact):.2e}")
    print(f"辛普森公式误差: {abs(impulse_simp - impulse_exact):.2e}")
    print(f"龙贝格积分误差: {abs(impulse_romb - impulse_exact):.2e}")
    print(f"高斯求积误差: {abs(impulse_gauss - impulse_exact):.2e}")
    
    # 计算速度变化 Δv = I/m
    delta_v = impulse_romb / mass
    print(f"\n速度变化: Δv = {delta_v:.6f} m/s")

    # 计算位移（对速度积分）
    # v(t) = ∫(F(t)/m)dt
    def velocity_function(t):
        return trapezoidal_rule(lambda tau: force_function(tau) / mass, 0, t, 50)
    
    # 可视化结果
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    t_plot = np.linspace(t_start, t_end, 200)
    
    # 力-时间曲线
    ax1 = axes[0, 0]
    F_plot = force_function(t_plot)
    ax1.plot(t_plot, F_plot, 'b-', linewidth=2)
    ax1.fill_between(t_plot, 0, F_plot, alpha=0.3)
    ax1.set_xlabel('时间 (s)', fontsize=11)
    ax1.set_ylabel('力 (N)', fontsize=11)
    ax1.set_title('力-时间曲线', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.text(0.5, 0.95, f'冲量 = {impulse_romb:.2f} N·s', 
             transform=ax1.transAxes, fontsize=10,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 速度-时间曲线
    ax2 = axes[0, 1]
    v_plot = np.array([velocity_function(t) for t in t_plot])
    ax2.plot(t_plot, v_plot, 'r-', linewidth=2)
    ax2.set_xlabel('时间 (s)', fontsize=11)
    ax2.set_ylabel('速度 (m/s)', fontsize=11)
    ax2.set_title('速度-时间曲线', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # 不同方法的误差比较
    ax3 = axes[1, 0]
    methods = ['梯形', '辛普森', '龙贝格', '高斯']
    errors = [
        abs(impulse_trap - impulse_exact),
        abs(impulse_simp - impulse_exact),
        abs(impulse_romb - impulse_exact),
        abs(impulse_gauss - impulse_exact)
    ]
    
    # 处理零误差，避免对数坐标问题
    errors_plot = [max(e, 1e-16) for e in errors]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    bars = ax3.bar(methods, errors_plot, color=colors, alpha=0.8)
    ax3.set_ylabel('绝对误差', fontsize=11)
    ax3.set_title('不同积分方法的误差比较', fontsize=12, fontweight='bold')
    ax3.set_yscale('log')
    ax3.set_ylim(1e-16, 1)  # 设置y轴范围
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 在柱状图上标注数值
    for bar, error in zip(bars, errors):
        height = bar.get_height()
        if error < 1e-15:
            label = '< 1e-15'
        else:
            label = f'{error:.2e}'
        ax3.text(bar.get_x() + bar.get_width()/2., max(height, 1e-15),
                label, ha='center', va='bottom', fontsize=9)
    
    # 收敛性分析
    ax4 = axes[1, 1]
    n_values = [10, 20, 50, 100, 200, 500]
    trap_errors = []
    simp_errors = []
    
    for n in n_values:
        I_trap = trapezoidal_rule(force_function, t_start, t_end, n)
        I_simp = simpson_rule(force_function, t_start, t_end, n)
        trap_errors.append(abs(I_trap - impulse_exact))
        simp_errors.append(abs(I_simp - impulse_exact))
    
    ax4.loglog(n_values, trap_errors, 'o-', label='梯形公式', linewidth=2, markersize=8)
    ax4.loglog(n_values, simp_errors, 's-', label='辛普森公式', linewidth=2, markersize=8)
    ax4.set_xlabel('子区间数 n', fontsize=11)
    ax4.set_ylabel('绝对误差', fontsize=11)
    ax4.set_title('收敛性分析', fontsize=12, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3, which='both')
    
    # 调整布局，避免图像过大
    plt.subplots_adjust(hspace=0.3, wspace=0.3)
    
    # 保存图片到当前目录
    save_path = 'physics_motion_result.png'
    plt.savefig(save_path, dpi=80, bbox_inches='tight', pad_inches=0.2)
    print(f"\n结果已保存到: {os.path.abspath(save_path)}")
    plt.show()


if __name__ == "__main__":
    main()
