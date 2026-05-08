import os
import sys

import torch
import torch.utils.data as data

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import glob
import random
import cv2

random.seed(1143)
output_dir = "F:/code/Low-light/Low_light-main/bitp"
# 读取图像
image_file = "F:/code/Low-light/SICE/Dataset_Part1/4/1.JPG"
image = Image.open(image_file)

# 将图像转换为RGB模式
image = image.convert("RGB")

# 转换为NumPy数组
data = np.array(image)

# 分离RGB通道
data_r = data[:, :, 0]
data_g = data[:, :, 1]
data_b = data[:, :, 2]

# 将每个通道的像素值转换为二进制位数组
def pixel_to_binary_array(image_channel):
    # 获取图像的尺寸
    height, width = image_channel.shape
    # 创建一个形状为 [height, width, 8] 的空白数组
    binary_array = np.zeros((height, width, 8), dtype=np.uint8)
    # 将像素值转换为8位二进制字符串
    for i in range(height):
        for j in range(width):
            binary_str = format(image_channel[i, j], '08b')
            binary_array[i, j] = np.array(list(binary_str), dtype=np.uint8)
    return binary_array

# 获取每个通道的二进制数组
binary_array_r = pixel_to_binary_array(data_r)
binary_array_g = pixel_to_binary_array(data_g)
binary_array_b = pixel_to_binary_array(data_b)
binary_array_transposed_r = np.transpose(binary_array_r, (2, 0, 1))
binary_array_transposed_g = np.transpose(binary_array_g, (2, 0, 1))
binary_array_transposed_b = np.transpose(binary_array_b, (2, 0, 1))

# fig, axes = plt.subplots(2, 4, figsize=(15, 7))
# for i in range(8):
#     ax = axes[i // 4, i % 4]
#     ax.imshow(binary_array_transposed_r[i], cmap='gray', vmin=0, vmax=1)
#     ax.set_title(f'R Bit Plane {i}')
#     ax.axis('off')
# plt.tight_layout()
# plt.show()
#
# fig, axes = plt.subplots(2, 4, figsize=(15, 7))
# for i in range(8):
#     ax = axes[i // 4, i % 4]
#     ax.imshow(binary_array_transposed_g[i], cmap='gray', vmin=0, vmax=1)
#     ax.set_title(f'G Bit Plane {i}')
#     ax.axis('off')
# plt.tight_layout()
# plt.show()
#
# fig, axes = plt.subplots(2, 4, figsize=(15, 7))
# for i in range(8):
#     ax = axes[i // 4, i % 4]
#     ax.imshow(binary_array_transposed_b[i], cmap='gray', vmin=0, vmax=1)
#     ax.set_title(f'B Bit Plane {i}')
#     ax.axis('off')
# plt.tight_layout()
# plt.show()
#
# # output_dir = 'bit_planes'
# # if not os.path.exists(output_dir):
# #     os.makedirs(output_dir)
# #
# # 保存每个位平面为图像
for i in range(8):
    print(i)
    bit_plane = binary_array_transposed_r[i] * 255  # 0-1 转换为 0-255
    bit_plane_image = Image.fromarray(bit_plane.astype(np.uint8))
    bit_plane_image.save(os.path.join(output_dir, f'R bit_plane_{i}.png'))

for i in range(8):
    print(i)
    bit_plane = binary_array_transposed_g[i] * 255  # 0-1 转换为 0-255
    bit_plane_image = Image.fromarray(bit_plane.astype(np.uint8))
    bit_plane_image.save(os.path.join(output_dir, f'G bit_plane_{i}.png'))

for i in range(8):
    print(i)
    bit_plane = binary_array_transposed_b[i] * 255  # 0-1 转换为 0-255
    bit_plane_image = Image.fromarray(bit_plane.astype(np.uint8))
    bit_plane_image.save(os.path.join(output_dir, f'B bit_plane_{i}.png'))

exit()
data_lowlight = (np.asarray(data_lowlight) / 255.0)
data_lowlight = torch.from_numpy(data_lowlight).float()
data_lowlight = data_lowlight.permute(2, 0, 1)

data_lowlight =  data_lowlight.permute(2, 0, 1)