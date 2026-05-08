import cv2
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import os
import math

output_dir = "F:/code/Low-light/Low_light-main/bitp"
image_file = "F:/code/Low-light/SICE/Dataset_Part1/4/1.JPG"
#
# # # 定义范围
# ranges = [(0, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 255)]
# #
# # ranges = [(0, 2), (0, 4), (0, 8), (0, 16), (0, 32), (0, 64), (0, 128), (0, 255)]
# #
# # 创建一个空列表来保存分解后的图像
# images = []
#
# # 对每个范围进行处理
# for r_min, r_max in ranges:
#     # 创建掩码，选择像素在指定范围内的部分
#     mask = (image >= r_min) & (image < r_max)
#
#     # 将掩码应用于图像，并保留符合范围的像素值
#     img_range = np.zeros_like(image)
#     img_range[mask] = image[mask]
#
#     # 将结果添加到图像列表
#     images.append(img_range)
#
# # 保存或显示生成的图像
# for i, img in enumerate(images):
#     cv2.imwrite(f'{output_dir}/image_range2_{i + 1}.png', img)
#
# image = cv2.imread(image_file, cv2.IMREAD_GRAYSCALE)
#
# # 定义阈值
# thresholds = [2, 4, 8, 16, 32, 64, 128]
# # thresholds = [32, 64, 96, 128, 160, 192, 224]
# #
# # # 创建一个空列表来保存分解后的图像
# binary_images = []
# #
# # 对每个阈值进行处理\
#
# for threshold in thresholds:
#     # 使用NumPy进行阈值处理：小于阈值的设为0，大于等于阈值的设为1
#     binary_image = (np.where(image >= threshold, 1, 0).astype(np.uint8))*255
#     # 将结果添加到图像列表
#     binary_images.append(binary_image)

# data_lowlight = Image.open(image_file)
# # 将图像像素值范围从 [0, 1] 映射到 [1, 255]
#
# data_lowlight = np.asarray(data_lowlight) / 255.0
# data_lowlight = (data_lowlight * 254.0) + 1
#
# # 对像素值进行对数变换
# data_lowlight = np.log(data_lowlight)
#
# # 计算 log(255)，并将 [0, log(255)] 分成 8 个部分
# log_255 = np.log(255)
# intervals = [i * log_255 / 8 for i in range(1, 8)]  # 8 个区间的边界值
# thresholds = list(intervals)
# # 创建一个空列表来存储每个区间的图像部分
#
# binary_images = []
# #
# # 对每个阈值进行处理\
#
# for threshold in thresholds:
#     # 使用NumPy进行阈值处理：小于阈值的设为0，大于等于阈值的设为1
#     binary_image = (np.where(data_lowlight >= threshold, 1, 0).astype(np.uint8))*255
#     # 将结果添加到图像列表
#     binary_images.append(binary_image)
#
# # 保存或显示生成的二值化图像
# for i, img in enumerate(binary_images):
#     cv2.imwrite(f'{output_dir}/binary_image_threshold_new_new_{thresholds[i]}.png', img)

data_lowlight = Image.open(image_file)

# ##############################################
# image = data_lowlight.convert("RGB")
#
# # 分离 RGB 通道
# r, g, b = image.split()
#
# # 将各通道转换为 NumPy 数组
# r.save(os.path.join(output_dir, "red_channel.jpg"))
# g.save(os.path.join(output_dir, "green_channel.jpg"))
# b.save(os.path.join(output_dir, "blue_channel.jpg"))
#
# # 打印形状和可视化各通道
# exit()
# #############################################



data_lowlight = np.asarray(data_lowlight)
def threshold_image(img, thresholds, values):
    output_img = np.zeros_like(img, dtype=np.float32)
    for i, (lower, upper) in enumerate(thresholds):
        mask = (img >= lower) & (img < upper)
        output_img[mask] = values[i]
    return output_img

# Define thresholds and values for each output image
thresholds_and_values = [
    ([(128, 256), (0, 128)], [1, 0]),                         # First image
    ([(0, 64), (64, 128), (128, 192), (192, 256)],            # Second image
     [0, 1/3, 2/3, 1]),
    ([(0, 32), (32, 64), (64, 96), (96, 128),                 # Third image
      (128, 160), (160, 192), (192, 224), (224, 256)],
     [0, 1/7, 2/7, 3/7, 4/7, 5/7, 6/7, 1]),
    ([(0, 16), (16, 32), (32, 48), (48, 64),                  # Fourth image
      (64, 80), (80, 96), (96, 112), (112, 128),
      (128, 144), (144, 160), (160, 176), (176, 192),
      (192, 208), (208, 224), (224, 240), (240, 256)],
     [i/15 for i in range(16)]),
    ([(0, 8), (8, 16), (16, 24), (24, 32),                    # Fifth image
      (32, 40), (40, 48), (48, 56), (56, 64),
      (64, 72), (72, 80), (80, 88), (88, 96),
      (96, 104), (104, 112), (112, 120), (120, 128),
      (128, 136), (136, 144), (144, 152), (152, 160),
      (160, 168), (168, 176), (176, 184), (184, 192),
      (192, 200), (200, 208), (208, 216), (216, 224),
      (224, 232), (232, 240), (240, 248), (248, 256)],
     [i/31 for i in range(32)]),
    # Sixth image: 64 intervals with values from 0 to 1/63, 2/63, ..., 63/63
    ([(i * 4, (i + 1) * 4) for i in range(64)],
     [i / 63 for i in range(64)]),
    # Seventh image: 128 intervals with values from 0 to 1/127, 2/127, ..., 127/127
    ([(i * 2, (i + 1) * 2) for i in range(128)],
     [i / 127 for i in range(128)])
]

output_images = []
for thresholds, values in thresholds_and_values:
    output_img = threshold_image(data_lowlight, thresholds, values)
    output_images.append(output_img)

for i, output_img in enumerate(output_images):
    output_img_uint8 = (output_img * 255).astype(np.uint8)
    Image.fromarray(output_img_uint8).save(f"{output_dir}/binary_image_threshold_new_new_{i+1}.png")
#
# 对每个阈值进行处理\

# for threshold in thresholds:
#     使用NumPy进行阈值处理：小于阈值的设为0，大于等于阈值的设为1
    # binary_image = (np.where(data_lowlight >= threshold, 1, 0).astype(np.uint8))*255
    # 将结果添加到图像列表
    # binary_images.append(binary_image)




# exit()
