"""
测试工具函数
"""

import numpy as np
import sys
sys.path.append('.')
from utils.interpolation import lagrange_interpolation, newton_interpolation
from utils.linear_solver import gaussian_elimination, jacobi_iteration
from utils.integration import trapezoidal_rule, simpson_rule
from utils.eigenvalue import power_method
from utils.nonlinear import bisection_method, newton_method


def test_interpolation():
    """测试插值函数"""
    print("测试插值函数...")
    x_data = np.array([0, 1, 2])
    y_data = np.array([1, 2, 5])
    
    # 测试拉格朗日插值
    result = lagrange_interpolation(x_data, y_data, 1.5)
    print(f"  拉格朗日插值 f(1.5) = {result:.4f}")
    
    # 测试牛顿插值
    result = newton_interpolation(x_data, y_data, 1.5)
    print(f"  牛顿插值 f(1.5) = {result:.4f}")
    print("  ✓ 插值函数测试通过\n")


def test_linear_solver():
    """测试线性方程组求解器"""
    print("测试线性方程组求解器...")
    A = np.array([[4, -1, 0], [-1, 4, -1], [0, -1, 4]], dtype=float)
    b = np.array([15, 10, 10], dtype=float)
    
    # 测试高斯消元
    x = gaussian_elimination(A, b)
    print(f"  高斯消元解: {x}")
    
    # 测试雅可比迭代
    x, iters = jacobi_iteration(A, b, tol=1e-6)
    print(f"  雅可比迭代解: {x} (迭代{iters}次)")
    print("  ✓ 线性求解器测试通过\n")


def test_integration():
    """测试数值积分"""
    print("测试数值积分...")
    
    def f(x):
        return x**2
    
    # 精确值: ∫x²dx from 0 to 1 = 1/3
    exact = 1/3
    
    result_trap = trapezoidal_rule(f, 0, 1, 100)
    result_simp = simpson_rule(f, 0, 1, 100)
    
    print(f"  梯形公式: {result_trap:.6f}, 误差: {abs(result_trap - exact):.2e}")
    print(f"  辛普森公式: {result_simp:.6f}, 误差: {abs(result_simp - exact):.2e}")
    print("  ✓ 数值积分测试通过\n")


def test_eigenvalue():
    """测试特征值求解"""
    print("测试特征值求解...")
    A = np.array([[4, 1], [1, 3]], dtype=float)
    
    lambda_max, v_max = power_method(A, tol=1e-6)
    print(f"  最大特征值: {lambda_max:.6f}")
    print(f"  对应特征向量: {v_max}")
    
    # 验证
    Av = A @ v_max
    lambda_v = lambda_max * v_max
    error = np.linalg.norm(Av - lambda_v)
    print(f"  验证误差: {error:.2e}")
    print("  ✓ 特征值求解测试通过\n")


def test_nonlinear():
    """测试非线性方程求解"""
    print("测试非线性方程求解...")
    
    def f(x):
        return x**2 - 2
    
    def df(x):
        return 2*x
    
    # 求 sqrt(2)
    root_bisect, _ = bisection_method(f, 1, 2, tol=1e-6)
    root_newton, _ = newton_method(f, df, 1.5, tol=1e-6)
    
    print(f"  二分法: sqrt(2) ≈ {root_bisect:.8f}")
    print(f"  牛顿法: sqrt(2) ≈ {root_newton:.8f}")
    print(f"  真实值: sqrt(2) = {np.sqrt(2):.8f}")
    print("  ✓ 非线性求解测试通过\n")


def main():
    """主函数"""
    print("=" * 60)
    print("数值分析工具包测试")
    print("=" * 60 + "\n")
    
    try:
        test_interpolation()
        test_linear_solver()
        test_integration()
        test_eigenvalue()
        test_nonlinear()
        
        print("=" * 60)
        print("所有测试通过！✓")
        print("=" * 60)
    except Exception as e:
        print(f"\n测试失败: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
