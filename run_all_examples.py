"""
运行所有示例的脚本
"""

import os
import sys


def run_example(script_path, description):
    """运行单个示例"""
    print("\n" + "=" * 80)
    print(f"运行示例: {description}")
    print("=" * 80)
    
    try:
        # 执行脚本
        exec(open(script_path, encoding='utf-8').read(), {'__name__': '__main__'})
        print(f"\n✓ {description} 完成")
        return True
    except Exception as e:
        print(f"\n✗ {description} 失败: {str(e)}")
        return False


def main():
    """主函数"""
    print("=" * 80)
    print("数值分析实践项目 - 运行所有示例")
    print("=" * 80)
    
    examples = [
        ("01_interpolation/curve_fitting.py", "插值法 - 曲线拟合"),
        ("01_interpolation/image_scaling.py", "插值法 - 图像缩放"),
        ("02_approximation/data_fitting.py", "函数逼近 - 数据拟合"),
        ("03_integration/physics_motion.py", "数值积分 - 物理运动"),
        ("04_linear_systems/circuit_analysis.py", "线性方程组 - 电路分析"),
        ("05_nonlinear/root_finding.py", "非线性方程 - 求根"),
        ("06_eigenvalue/stability_analysis.py", "特征值 - 稳定性分析"),
    ]
    
    results = []
    
    for script, desc in examples:
        if os.path.exists(script):
            success = run_example(script, desc)
            results.append((desc, success))
        else:
            print(f"\n⚠ 文件不存在: {script}")
            results.append((desc, False))
    
    # 总结
    print("\n" + "=" * 80)
    print("运行总结")
    print("=" * 80)
    
    success_count = sum(1 for _, success in results if success)
    total_count = len(results)
    
    for desc, success in results:
        status = "✓" if success else "✗"
        print(f"{status} {desc}")
    
    print(f"\n成功: {success_count}/{total_count}")


if __name__ == "__main__":
    main()
