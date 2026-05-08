import torch
import cv2
import torch.nn as nn
import torchvision
import torch.backends.cudnn as cudnn
import torch.optim
import os
import sys
import argparse
import time
import dataloader_new as dataloader
import model_new as model
import numpy as np
from torchvision import transforms
from PIL import Image
from pytorch_msssim import ssim, SSIM
import glob
import time
import scipy.signal as signal


def reflection(im):
    mr, mg, mb = torch.split(im, 1, dim=1)
    r = mr / (mr + mg + mb + 0.0001)
    g = mg / (mr + mg + mb + 0.0001)
    b = mb / (mr + mg + mb + 0.0001)
    return torch.cat([r, g, b], dim=1)


def luminance(s):
    return ((s[:, 0, :, :] + s[:, 1, :, :] + s[:, 2, :, :])).unsqueeze(1)

def PSNR(pred, gt, data_range=1.0):
    mse = torch.mean((pred - gt) ** 2)
    return 20 * torch.log10(data_range/torch.sqrt(mse))


def SSIM_shit(img1, img2):
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]  # valid
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()


def eval(img_low, img_high, epoch):
    os.environ['CUDA_VISIBLE_DEVICES'] = '5'
    data_lowlight = Image.open(img_low)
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
    bit_data = torch.from_numpy(combined_array).float().unsqueeze(0).cuda()
    data_lowlight = (np.asarray(data_lowlight) / 255.0)
    data_lowlight = torch.from_numpy(data_lowlight).float()
    data_lowlight = data_lowlight.permute(2, 0, 1)
    data_lowlight = data_lowlight.cuda().unsqueeze(0)
    net = model.bitenhanced()

    net.load_state_dict(torch.load(f'snapshots_light/Epoch{epoch}.pth')['net'])
    net = net.cuda()
    start = time.time()

    out0, _, _, out = net(data_lowlight.to("cuda"), bit_data.to("cuda"))
    data_highlight = Image.open(img_high)
    data_highlight = np.asarray(data_highlight) / 255.0
    data_highlight = torch.from_numpy(data_highlight).float()
    data_highlight = data_highlight.permute(2, 0, 1)
    data_highlight = data_highlight.cuda().unsqueeze(0)

    net = model.bitenhanced()
    end_time = (time.time() - start)
    #print(f'SSIM: {SSIM(out_np, data_highlight)}, PSNR: {PSNR(out_np, data_highlight)}, {end_time:.2f}')
    ssim = SSIM(data_range=1.0, size_average=True, channel=3)
    ssim1 = ssim(out0, data_highlight)
    psnr1 = PSNR(out0, data_highlight)
    ssim2 = ssim(out, data_highlight)
    psnr2 = PSNR(out, data_highlight)
    print("        first blood                              第一阶段 的评价结果")
    print(f'STAGE I: SSIM: {ssim1}, PSNR: {psnr1}, {end_time:.4f}s')
    print("        double kill                              第二阶段 的评价结果")
    print(f'STAGE II: SSIM: {ssim2}, PSNR: {psnr2}, {end_time:.4f}s')

    if not os.path.exists('nb_results'):
        os.makedirs('nb_results')

    torchvision.utils.save_image(out0.squeeze(0), f'nb_results/Epoch{epoch}-stageI-{img_low.split("/")[-1]}')
    torchvision.utils.save_image(out.squeeze(0), f'nb_results/Epoch{epoch}-stageII-{img_low.split("/")[-1]}')

    return ssim1, psnr1, ssim2, psnr2


def test(epoch):
    with torch.no_grad():
        filePath_l = '../LOLDataset/eval15/low'
        filePath_h = '../LOLDataset/eval15/high'
        file_list_l = os.listdir(filePath_l)
        ssim1 = 0
        psnr1 = 0
        ssim2 = 0
        psnr2 = 0
        for file_name in file_list_l:
            # img_low = os.path.join(filePath_l, file_name)
            # img_high = os.path.join(filePath_h, file_name)
            img_low = filePath_l + '/' + file_name
            img_high = filePath_h + '/' + file_name
            s1, p1, s2, p2 = eval(img_low, img_high, epoch)
            ssim1 = ssim1 + s1
            psnr1 = psnr1 + p1
            ssim2 = ssim2 + s2
            psnr2 = psnr2 + p2
        l = len(file_list_l)
        print("        first blood     第一阶段 的平均评价结果")
        print(f'STAGE I: SSIM: {(ssim1 * 1.0) / l}, PSNR: {(psnr1 * 1.0) / l}')
        print("        double kill     第二阶段 的平均评价结果")
        print(f'STAGE II: SSIM: {(ssim2 * 1.0) / l}, PSNR: {(psnr2 * 1.0) / l}')

if __name__ == '__main__':
    pass
