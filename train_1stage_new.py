import torch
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
import Myloss
import numpy as np
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter
from pytorch_msssim import ssim
from test_1stage_new import test



def reflection(im):
    mr, mg, mb = torch.split(im, 1, dim=1)
    r = mr / (mr + mg + mb + 0.0001)
    g = mg / (mr + mg + mb + 0.0001)
    b = mb / (mr + mg + mb + 0.0001)
    return torch.cat([r, g, b], dim=1)


def luminance(s):
    return ((s[:, 0, :, :] + s[:, 1, :, :] + s[:, 2, :, :])).unsqueeze(1)

def train(config):
    os.environ['CUDA_VISIBLE_DEVICES']='0'

    # light_net = model.light_net().cuda()
    bitenhance = model.bitenhanced().cuda()
    optimizer_light = torch.optim.Adam(bitenhance.light_net.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    optimizer_denoise = torch.optim.Adam(bitenhance.denoise.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    if config.load_pretrain == True:
        bitenhance.load_state_dict(torch.load(config.pretrain_dir)['net'])
        optimizer_light.load_state_dict(torch.load(config.pretrain_dir)['optimizer_light'])
        optimizer_denoise.load_state_dict(torch.load(config.pretrain_dir)['optimizer_denoise'])
    train_dataset = dataloader.lowlight_loader(config.lowlight_images_path)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=config.train_batch_size, shuffle=True, num_workers=config.num_workers, pin_memory=True)

    L_gcolor = Myloss.L_color()
    L_exp = Myloss.L_exp(4, 0.8)
    L_smo = Myloss.L_SMO()
    L_locl = Myloss.L_localcolor()
    L_gra = Myloss.L_gradient()

    scheduler_light = torch.optim.lr_scheduler.StepLR(optimizer_light, step_size=250, gamma=0.99)
    scheduler_denoise = torch.optim.lr_scheduler.StepLR(optimizer_denoise, step_size=250, gamma=0.99)

    # light_net.train()
    bitenhance.train()
    loss_idx_value = 0
    iteration = 0
    for epoch in range(config.num_epochs):
        for img_lowlight, img_bitplane in train_loader:
            iteration += 1
            img_lowlight = img_lowlight.cuda()
            img_bitplane = img_bitplane.cuda()
            # n, c, h, w = img_lowlight.size()
            # sigma = 0.005 * np.random.rand(1)
            # # sigma = 0.01
            # gaussian_noise = np.zeros((3, h, w), dtype=np.float32)
            # noise_r = np.random.normal(0.0, sigma, (1, h, w)).astype(np.float32)
            # noise_g = np.random.normal(0.0, sigma/2, (1, h, w)).astype(np.float32)
            # noise_b = np.random.normal(0.0, sigma, (1, h, w)).astype(np.float32)
            # gaussian_noise += np.concatenate((noise_r, noise_g, noise_b), axis=0)
            # gaussian_noise = torch.from_numpy(gaussian_noise)
            # gaussian_noise = gaussian_noise.repeat([n, 1, 1, 1])
            #
            # # img_re = reflection(img_lowlight)
            # img_lu = luminance(img_lowlight)
            # #
            # img_lowlight_noise = (img_lowlight + (1 - img_lu / 3) * gaussian_noise.cuda()).clip(max=1, min=0)
            #
            # img_re_no = reflection(img_lowlight_noise)
            # img_lu_no = luminance(img_lowlight_noise)

            # 原本的
            enhanced_image,  rr1, rr2, img_final = bitenhance(img_lowlight, img_bitplane)
            loss_smo = 1000 * L_smo(rr1) + 5000 * L_smo(rr2)  # 1000
            loss_exp = 5 * torch.mean(L_exp(enhanced_image, img_lowlight))  # 5
            loss_locl = 1000 * torch.mean(L_locl(enhanced_image, img_lowlight))  # 800
            loss_gcol = 1500 * torch.mean(L_gcolor(enhanced_image))  # 20
            # 瞎几把调版本
            # enhanced_image, rr1, rr2, img_final = bitenhance(img_lowlight, img_bitplane)
            # loss_smo = 10000 * L_smo(rr1) + 50000 * L_smo(rr2)  # 1000
            # loss_exp = 5 * torch.mean(L_exp(enhanced_image, img_lowlight))  # 5
            # loss_locl = 2000 * torch.mean(L_locl(enhanced_image, img_lowlight))  # 800
            # loss_gcol = 3000 * torch.mean(L_gcolor(enhanced_image))  # 20

            loss_light = loss_exp + loss_smo + loss_locl + loss_gcol# + loss_spa#+ loss_col# + Loss_TV#+ loss_spa# + loss_smooth #+ loss_noise + loss_exp+ loss_col+ loss_spa  Loss_TV +  loss_locl
            loss_idx_value += 1

            optimizer_light.zero_grad()
            # loss_light.backward(retain_graph=True)
            loss_light.backward()
            torch.nn.utils.clip_grad_norm(bitenhance.light_net.parameters(),config.grad_clip_norm)
            optimizer_light.step()

            # img_final = denoise_net(img_normlight_noise)
            img_normlight = enhanced_image.detach()
            loss_deno_sb = 10 * torch.mean(1 - ssim(img_final, img_normlight)) + \
                        40 * torch.mean(L_gra(img_final, img_normlight))
            loss_smo_fuck = 1 * torch.mean(L_smo(img_final))
            # loss_deno = 50000 * torch.mean(criterion(enhanced_image, xe))
            # loss_deno = 100 * torch.mean((1 - ssim(xd, img_lowlight)))
            loss_noise = 10 * (loss_deno_sb + loss_smo_fuck)

            optimizer_denoise.zero_grad()
            loss_noise.backward()
            torch.nn.utils.clip_grad_norm(bitenhance.denoise.parameters(), config.grad_clip_norm)
            optimizer_denoise.step()

            scheduler_light.step()
            scheduler_denoise.step()

            if (iteration % config.display_iter) == 0:
                #print("Loss at iteration", iteration + 1, ":", loss_light.item(), loss_noise.item())
                #print(f"Loss at iteration {iteration}: {loss_light.item():.4f}, {loss_noise.item():.4f}")
                print(f"Loss at iteration {iteration}: [loss: {loss_light.item():.4f}] loss_smo: {loss_smo.item():.4f}, loss_exp: {loss_exp.item():.4f}, loss_locl: {loss_locl.item():.4f}, loss_gcol: {loss_gcol.item():.4f}, loss_noise: {loss_noise.item():.4f}")
            #if (iteration % config.snapshot_iter) == 0:
        torch.save({'net': bitenhance.state_dict(), 'optimizer_light': optimizer_light.state_dict(), 'optimizer_denoise': optimizer_denoise.state_dict()}, config.snapshots_folder + "Epoch" + str(epoch) + '.pth')
        print(f"第{epoch}结束啦！！！愉快的测试环节开始啦啦啦啦！！！")
        test(epoch)
        print(f"第{epoch}的测试环节结束啦QAQ TAT！！！愉快的训练环节开始啦啦啦啦！！！")



if __name__ == "__main__":
    start1 = time.perf_counter()
    parser = argparse.ArgumentParser()

    # Input Parameters
    parser.add_argument('--lowlight_images_path', type=str, default="../SICE/Dataset_Part1")
    #parser.add_argument('--lr', type=float, default=0.00001)#0.00001
    parser.add_argument('--lr', type=float, default=1e-4)#0.00001

    parser.add_argument('--weight_decay', type=float, default=0.0001)
    parser.add_argument('--grad_clip_norm', type=float, default=0.1)

    parser.add_argument('--num_epochs', type=int, default=500)  # initial value 200
    parser.add_argument('--train_batch_size', type=int, default=2)
    parser.add_argument('--val_batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--display_iter', type=int, default=30)
    parser.add_argument('--snapshot_iter', type=int, default=30)
    parser.add_argument('--snapshots_folder', type=str, default="snapshots_light/")
    parser.add_argument('--load_pretrain', type=bool, default=False)
    parser.add_argument('--pretrain_dir', type=str, default="")

    config = parser.parse_args()

    if not os.path.exists(config.snapshots_folder):
        os.mkdir(config.snapshots_folder)


    train(config)
    end1 = time.perf_counter()
    print("final is in : %s Seconds " % (end1 - start1))

