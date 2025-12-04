"""
图像缩放应用 - 使用插值法
演示：拉格朗日插值和牛顿插值在图像处理中的应用
"""

import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # 使用 TkAgg 后端，避免 Qt 问题
import matplotlib.pyplot as plt
from PIL import Image
import sys
import os

# 配置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

sys.path.append('..')
from utils.interpolation import lagrange_interpolation, newton_interpolation


def create_test_image():
    """创建一个简单的测试图像"""
    size = 8
    img = np.zeros((size, size))
    # 创建一个简单的图案
    img[2:6, 2:6] = 255
    img[3:5, 3:5] = 128
    return img


def interpolate_image(img, scale_factor, method='lagrange'):
    """
    使用插值法缩放图像
    
    参数:
        img: 原始图像
        scale_factor: 缩放因子
        method: 插值方法 ('lagrange' 或 'newton')
    返回:
        缩放后的图像
    """
    old_h, old_w = img.shape
    new_h = int(old_h * scale_factor)
    new_w = int(old_w * scale_factor)
    
    new_img = np.zeros((new_h, new_w))
    
    # 对每一行进行插值
    for i in range(new_h):
        # 计算在原图中的位置
        old_i = i / scale_factor
        
        # 找到最近的几个点
        i_start = max(0, int(old_i) - 1)
        i_end = min(old_h - 1, int(old_i) + 2)
        
        if i_end - i_start < 2:
            continue
        
        x_data = np.arange(i_start, i_end + 1)
        
        for j in range(new_w):
            old_j = j / scale_factor
            
            j_start = max(0, int(old_j) - 1)
            j_end = min(old_w - 1, int(old_j) + 2)
            
            if j_end - j_start < 2:
                continue
            
            y_data = np.arange(j_start, j_end + 1)
            
            # 先对行插值
            row_values = []
            for x in x_data:
                z_data = img[x, j_start:j_end+1]
                if method == 'lagrange':
                    val = lagrange_interpolation(y_data, z_data, old_j)
                else:
                    val = newton_interpolation(y_data, z_data, old_j)
                row_values.append(val)
            
            # 再对列插值
            if method == 'lagrange':
                new_img[i, j] = lagrange_interpolation(x_data, np.array(row_values), old_i)
            else:
                new_img[i, j] = newton_interpolation(x_data, np.array(row_values), old_i)
    
    return np.clip(new_img, 0, 255)


def main():
    """主函数"""
    print("=" * 60)
    print("图像缩放应用 - 插值法演示")
    print("=" * 60)
    
    # 创建测试图像
    original_img = create_test_image()
    
    # 缩放因子
    scale_factor = 3
    
    print(f"\n原始图像大小: {original_img.shape}")
    print(f"缩放因子: {scale_factor}")
    
    # 使用拉格朗日插值
    print("\n使用拉格朗日插值进行缩放...")
    lagrange_img = interpolate_image(original_img, scale_factor, method='lagrange')
    print(f"缩放后图像大小: {lagrange_img.shape}")
    
    # 使用牛顿插值
    print("\n使用牛顿插值进行缩放...")
    newton_img = interpolate_image(original_img, scale_factor, method='newton')
    print(f"缩放后图像大小: {newton_img.shape}")
    
    # 可视化结果
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(original_img, cmap='gray', interpolation='nearest')
    axes[0].set_title(f'原始图像 ({original_img.shape[0]}x{original_img.shape[1]})')
    axes[0].axis('off')
    
    axes[1].imshow(lagrange_img, cmap='gray', interpolation='nearest')
    axes[1].set_title(f'拉格朗日插值 ({lagrange_img.shape[0]}x{lagrange_img.shape[1]})')
    axes[1].axis('off')
    
    axes[2].imshow(newton_img, cmap='gray', interpolation='nearest')
    axes[2].set_title(f'牛顿插值 ({newton_img.shape[0]}x{newton_img.shape[1]})')
    axes[2].axis('off')
    
    plt.tight_layout()
    
    # 保存图片到当前目录
    save_path = 'image_scaling_result.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n结果已保存到: {os.path.abspath(save_path)}")
    plt.show()
    
    # 计算两种方法的差异
    diff = np.abs(lagrange_img - newton_img)
    print(f"\n两种方法的最大差异: {np.max(diff):.6f}")
    print(f"平均差异: {np.mean(diff):.6f}")


if __name__ == "__main__":
    main()
