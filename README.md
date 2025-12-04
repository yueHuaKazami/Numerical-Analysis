# 数值分析实践项目

这是一个综合性的数值分析应用项目，包含多个实际应用场景。

## 项目结构

```
numerical-analysis-apps/
├── 01_interpolation/        # 插值法应用
│   ├── image_scaling.py     # 图像缩放（拉格朗日、牛顿插值）
│   └── curve_fitting.py     # 曲线拟合（埃尔米特插值）
├── 02_approximation/        # 函数逼近应用
│   └── data_fitting.py      # 实验数据拟合
├── 03_integration/          # 数值积分应用
│   └── physics_motion.py    # 物理运动模拟
├── 04_linear_systems/       # 线性方程组应用
│   └── circuit_analysis.py  # 电路分析
├── 05_nonlinear/            # 非线性方程应用
│   └── root_finding.py      # 方程求根
├── 06_eigenvalue/           # 特征值应用
│   └── stability_analysis.py# 系统稳定性分析
├── utils/                   # 工具函数
│   ├── __init__.py
│   ├── interpolation.py     # 插值算法实现
│   ├── linear_solver.py     # 线性方程组求解器
│   ├── integration.py       # 数值积分方法
│   ├── nonlinear.py         # 非线性方程求解
│   └── eigenvalue.py        # 特征值求解
└── requirements.txt         # 依赖包
```

## 应用场景说明

### 1. 插值法应用
- **图像缩放**：使用拉格朗日和牛顿插值实现图像的放大缩小
- **曲线拟合**：使用埃尔米特插值拟合带导数信息的曲线

### 2. 函数逼近应用
- **实验数据拟合**：最小二乘法拟合实验数据

### 3. 数值积分应用
- **物理运动模拟**：计算变力作用下的位移和速度

### 4. 线性方程组应用
- **电路分析**：使用直接法和迭代法求解电路节点电压

### 5. 非线性方程应用
- **方程求根**：二分法、牛顿法、割线法求解非线性方程

### 6. 特征值应用
- **稳定性分析**：分析动力系统的稳定性

## 安装依赖

```bash
pip install -r requirements.txt
```

## 运行示例

```bash
# 运行曲线拟合示例
python 01_interpolation/curve_fitting.py

# 运行电路分析示例
python 04_linear_systems/circuit_analysis.py

# 运行稳定性分析示例
python 06_eigenvalue/stability_analysis.py

# 运行所有示例
python run_all_examples.py
```

## 学习建议

1. 从简单的插值应用开始
2. 逐步深入到线性方程组和特征值问题
3. 每个应用都包含详细注释和可视化结果
4. 可以修改参数观察不同算法的效果
