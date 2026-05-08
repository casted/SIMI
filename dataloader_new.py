import os
import sys

import torch
import torch.utils.data as data

import numpy as np
from PIL import Image
import glob
import random
import cv2

random.seed(1143)


def populate_train_list(lowlight_images_path):

    # image_list_lowlight = glob.glob(lowlight_images_path + "/*.jpg")
    image_list_lowlight = glob.glob(os.path.join(lowlight_images_path, "*/*.jpg"))


    train_list = image_list_lowlight

    random.shuffle(train_list)

    return train_list


class lowlight_loader(data.Dataset):

    def __init__(self, lowlight_images_path):

        self.train_list = populate_train_list(lowlight_images_path)
        self.size = 512

        self.data_list = self.train_list
        print("Total training examples:", len(self.train_list))

    def __getitem__(self, index):
        data_lowlight_path = self.data_list[index]

        data_lowlight = Image.open(data_lowlight_path)

        data_lowlight = data_lowlight.resize(
            (self.size, self.size), Image.LANCZOS)

        data = np.array(data_lowlight)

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
                    binary_array[i, j] = np.array(
                        list(binary_str), dtype=np.uint8)
            return binary_array

        # 获取每个通道的二进制数组
        binary_array_r = pixel_to_binary_array(data_r)
        binary_array_g = pixel_to_binary_array(data_g)
        binary_array_b = pixel_to_binary_array(data_b)
        binary_array_transposed_r = np.transpose(binary_array_r, (2, 0, 1))
        # binary_array_transposed_r = binary_array_transposed_r[2:, :, :]
        binary_array_transposed_g = np.transpose(binary_array_g, (2, 0, 1))
        # binary_array_transposed_g = binary_array_transposed_g[2:, :, :]
        binary_array_transposed_b = np.transpose(binary_array_b, (2, 0, 1))
        # binary_array_transposed_b = binary_array_transposed_b[2:, :, :]
        combined_array = np.concatenate(
            (binary_array_transposed_r, binary_array_transposed_g, binary_array_transposed_b), axis=0)
        bit_data = torch.from_numpy(combined_array).float()

        data_lowlight = (np.asarray(data_lowlight)/255.0)
        data_lowlight = torch.from_numpy(data_lowlight).float()
        data_lowlight = data_lowlight.permute(2, 0, 1)

        return data_lowlight, bit_data

    def __len__(self):
        return len(self.data_list)
