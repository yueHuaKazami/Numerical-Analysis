# 使用指南

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行单个示例

```bash
# 运行曲线拟合示例
python 01_interpolation/curve_fitting.py

# 运行电路分析示例
python 04_linear_systems/circuit_analysis.py

# 运行稳定性分析示例
python 06_eigenvalue/stability_analysis.py
```

### 3. 运行所有示例

```bash
python run_all_examples.py
```

## 各模块详细说明

### 1. 插值法应用 (01_interpolation/)

#### curve_fitting.py - 曲线拟合
- **算法**: 埃尔米特插值、拉格朗日插值
- **应用场景**: 汽车运动轨迹拟合（位置和速度）
- **学习要点**: 
  - 埃尔米特插值如何利用导数信息
  - 与拉格朗日插值的对比
  - 在物理问题中的应用

#### image_scaling.py - 图像缩放
- **算法**: 拉格朗日插值、牛顿插值
- **应用场景**: 图像放大缩小
- **学习要点**:
  - 二维插值的实现
  - 两种插值方法的等价性
  - 插值在图像处理中的应用

### 2. 函数逼近应用 (02_approximation/)

#### data_fitting.py - 数据拟合
- **算法**: 最小二乘法
- **应用场景**: 实验数据的多项式拟合
- **学习要点**:
  - 最小二乘法的原理
  - 过拟合和欠拟合
  - 如何选择合适的多项式次数

### 3. 数值积分应用 (03_integration/)

#### physics_motion.py - 物理运动模拟
- **算法**: 梯形公式、辛普森公式、龙贝格积分、高斯求积
- **应用场景**: 计算变力作用下的冲量和速度
- **学习要点**:
  - 不同积分方法的精度比较
  - 收敛性分析
  - 在物理问题中的应用

### 4. 线性方程组应用 (04_linear_systems/)

#### circuit_analysis.py - 电路分析
- **算法**: 高斯消元法、雅可比迭代、高斯-赛德尔迭代、SOR迭代
- **应用场景**: 电路节点电压求解
- **学习要点**:
  - 直接法与迭代法的比较
  - 迭代法的收敛速度
  - 在电路分析中的应用

### 5. 非线性方程应用 (05_nonlinear/)

#### root_finding.py - 方程求根
- **算法**: 二分法、牛顿法、割线法
- **应用场景**: 求解非线性方程的根
- **学习要点**:
  - 不同求根方法的收敛速度
  - 牛顿法的二次收敛性
  - 方法的适用条件

### 6. 特征值应用 (06_eigenvalue/)

#### stability_analysis.py - 系统稳定性分析
- **算法**: 幂法、反幂法、QR算法
- **应用场景**: 动力系统稳定性判断
- **学习要点**:
  - 特征值与系统稳定性的关系
  - 不同特征值求解方法
  - 在控制系统中的应用

## 学习路径建议

### 初学者路径
1. 从插值法开始 (01_interpolation/)
2. 学习数值积分 (03_integration/)
3. 掌握线性方程组求解 (04_linear_systems/)

### 进阶路径
1. 函数逼近与拟合 (02_approximation/)
2. 非线性方程求解 (05_nonlinear/)
3. 特征值问题 (06_eigenvalue/)

## 修改和扩展

### 修改参数
每个示例文件中的参数都可以修改，例如：

```python
# 在 circuit_analysis.py 中修改电路参数
A = np.array([
    [3.0, -1.0, -1.0, 0.0, 0.0],
    # ... 修改这里的值
])
```

### 添加新的应用
1. 在相应目录下创建新的 Python 文件
2. 导入 utils 中的算法
3. 实现你的应用逻辑

示例：
```python
import sys
sys.path.append('..')
from utils.interpolation import lagrange_interpolation

# 你的代码
```

## 常见问题

### Q: 图像不显示怎么办？
A: 确保安装了 matplotlib，并且在支持图形界面的环境中运行。

### Q: 如何保存结果？
A: 每个示例都会自动保存图像到相应目录，文件名为 `*_result.png`。

### Q: 如何调整算法精度？
A: 修改 `tol` 参数，例如：
```python
result = jacobi_iteration(A, b, tol=1e-8)  # 提高精度
```

### Q: 遇到收敛问题怎么办？
A: 尝试：
1. 增加最大迭代次数 `max_iter`
2. 调整初始值
3. 检查问题是否满足收敛条件

## 进一步学习

- 阅读每个算法的实现代码 (utils/ 目录)
- 修改参数观察结果变化
- 尝试将算法应用到自己的问题中
- 比较不同算法的性能和精度
