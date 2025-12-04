"""
曲线拟合应用 - 使用埃尔米特插值
演示：拟合带导数信息的曲线（如速度-时间曲线）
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
from utils.interpolation import hermite_interpolation, lagrange_interpolation


def main():
    """主函数"""
    print("=" * 60)
    print("曲线拟合应用 - 埃尔米特插值演示")
    print("=" * 60)
    
    # 模拟实验数据：汽车的位置和速度
    # 时间点（秒）
    t_data = np.array([0, 2, 4, 6, 8])
    # 位置（米）
    s_data = np.array([0, 10, 30, 55, 80])
    # 速度（米/秒）- 导数信息
    v_data = np.array([0, 8, 12, 10, 5])
    
    print("\n实验数据:")
    print("时间(s):", t_data)
    print("位置(m):", s_data)
    print("速度(m/s):", v_data)
    
    # 生成插值点
    t_interp = np.linspace(0, 8, 100)
    
    # 使用埃尔米特插值（考虑导数信息）
    s_hermite = np.array([hermite_interpolation(t_data, s_data, v_data, t) 
                          for t in t_interp])
    
    # 使用拉格朗日插值（不考虑导数信息）作为对比
    s_lagrange = np.array([lagrange_interpolation(t_data, s_data, t) 
                           for t in t_interp])
    
    # 可视化结果
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # 位置曲线
    ax1.plot(t_interp, s_hermite, 'b-', label='埃尔米特插值（考虑速度）', linewidth=2)
    ax1.plot(t_interp, s_lagrange, 'r--', label='拉格朗日插值（不考虑速度）', linewidth=2)
    ax1.plot(t_data, s_data, 'ko', markersize=8, label='实验数据点')
    ax1.set_xlabel('时间 (秒)', fontsize=12)
    ax1.set_ylabel('位置 (米)', fontsize=12)
    ax1.set_title('位置-时间曲线', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # 速度曲线（通过数值微分得到）
    dt = t_interp[1] - t_interp[0]
    v_hermite = np.gradient(s_hermite, dt)
    v_lagrange = np.gradient(s_lagrange, dt)
    
    ax2.plot(t_interp, v_hermite, 'b-', label='埃尔米特插值导出的速度', linewidth=2)
    ax2.plot(t_interp, v_lagrange, 'r--', label='拉格朗日插值导出的速度', linewidth=2)
    ax2.plot(t_data, v_data, 'ko', markersize=8, label='实测速度')
    ax2.set_xlabel('时间 (秒)', fontsize=12)
    ax2.set_ylabel('速度 (米/秒)', fontsize=12)
    ax2.set_title('速度-时间曲线', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图片到当前目录
    save_path = 'curve_fitting_result.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n结果已保存到: {os.path.abspath(save_path)}")
    plt.show()
    
    # 分析结果
    print("\n分析:")
    print("埃尔米特插值的优势：")
    print("1. 考虑了导数信息（速度），曲线更符合物理规律")
    print("2. 在数据点处不仅函数值匹配，导数也匹配")
    print("3. 曲线更加光滑，避免了不合理的振荡")
    
    # 计算在数据点处的速度误差
    print("\n在数据点处的速度匹配情况:")
    for i, t in enumerate(t_data):
        idx = np.argmin(np.abs(t_interp - t))
        v_h = v_hermite[idx]
        v_l = v_lagrange[idx]
        print(f"t={t}s: 实测={v_data[i]:.2f}, 埃尔米特={v_h:.2f}, 拉格朗日={v_l:.2f}")


if __name__ == "__main__":
    main()
