import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

TAIL_FLAG = True 
LIGHT_FLAG = True  
DENO_FLAG = False  


def reflection(im):
    mr, mg, mb = torch.split(im, 1, dim=1)
    r = mr / (mr + mg + mb + 0.0001)
    g = mg / (mr + mg + mb + 0.0001)
    b = mb / (mr + mg + mb + 0.0001)
    return torch.cat([r, g, b], dim=1)


def luminance(s):
    return ((s[:, 0, :, :] + s[:, 1, :, :] + s[:, 2, :, :])).unsqueeze(1)


class denoise_net(nn.Module):

    def __init__(self):
        super(denoise_net, self).__init__()

        self.relu = nn.ReLU(inplace=True)
        self.tanh = nn.Tanh()
        self.sigmoid = nn.Sigmoid()
        number_f = 32
        self.bn = nn.BatchNorm2d(number_f)

        self.d_e_conv1 = nn.Conv2d(32 + 3, number_f, 3, 1, 1, bias=True)
        self.d_e_conv2 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.d_e_conv3 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.d_e_conv4 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.d_e_conv5 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True)
        self.d_e_conv6 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True)
        self.d_e_conv7 = nn.Conv2d(number_f * 2, 3, 3, 1, 1, bias=True)
        if DENO_FLAG:
            self.Conv = nn.ModuleList([ConvBNReLU(3 * 4, 10),
                                       ConvBNReLU(10, 10, dilation=2),
                                       ConvBNReLU(10, 6, dilation=3)])
            self.Conv2 = nn.ModuleList([ConvBNReLU(3 * 2 + 6, 6),
                                        ConvBNReLU(6, 6, dilation=2),
                                        ConvBNReLU(6, 3, dilation=3)])

            self.CBAMLayer2 = CBAMLayer(6 + 3 * 2)
        else:
           
            self.CBAMLayer2 = CBAMLayer(32 + 3)
            self.Conv2 = nn.ModuleList([ConvBNReLU(32 + 3, 32 + 3),
                                        ConvBNReLU(32 + 3, 32 + 3, dilation=2),
                                        ConvBNReLU(32 + 3, 32 + 3, dilation=3)])

         

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x_denoise, xo, bitplane, x7):
        if TAIL_FLAG:
            if DENO_FLAG:
                for i, l in enumerate(self.Conv):
                    bitplane = l(bitplane)
               
                x_denoise = torch.cat((x_denoise, bitplane), dim=1)
                x_denoise = self.CBAMLayer2(x_denoise)
                for i, l in enumerate(self.Conv2):
                    x_denoise = l(x_denoise)
            else:
                
                x_denoise = torch.cat((x_denoise, x7), dim=1)
                x_denoise = self.CBAMLayer2(x_denoise)
                for i, l in enumerate(self.Conv2):
                    x_denoise = l(x_denoise)

       

        x1 = self.relu(self.d_e_conv1(x_denoise))
        x2 = self.relu(self.d_e_conv2(x1))
        
        x3 = self.relu(self.d_e_conv3(x2))
       
        x4 = self.relu(self.d_e_conv4(x3))
       
        x5 = self.relu(self.d_e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.d_e_conv6(torch.cat([x2, x5], 1)))
        xe = self.sigmoid(self.d_e_conv7(torch.cat([x1, x6], 1)))
        
        return xe


class light_net(nn.Module):

    def __init__(self):
        super(light_net, self).__init__()

        self.relu = nn.ReLU(inplace=True)
        self.tanh = nn.Tanh()
        self.sigmoid = nn.Sigmoid()
        number_f = 32

        self.e_conv1 = nn.Conv2d(3 * 9, number_f, 3, 1, 1, bias=True)
        self.e_conv1_a = nn.Conv2d(number_f, 3, 3, 1, 1, bias=True)
        self.e_conv1_b = nn.Conv2d(number_f, 3, 3, 1, 1, bias=True)

        self.e_conv2 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv2_a = nn.Conv2d(number_f, 3, 3, 1, 1, bias=True)
        self.e_conv2_b = nn.Conv2d(number_f, 3, 3, 1, 1, bias=True)

        self.e_conv3 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv3_a = nn.Conv2d(number_f, 3, 3, 1, 1, bias=True)
        self.e_conv3_b = nn.Conv2d(number_f, 3, 3, 1, 1, bias=True)

        self.e_conv4 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv4_a = nn.Conv2d(number_f, 3, 3, 1, 1, bias=True)
        self.e_conv4_b = nn.Conv2d(number_f, 3, 3, 1, 1, bias=True)

        self.e_conv5 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv5_a = nn.Conv2d(number_f, 3, 3, 1, 1, bias=True)
        self.e_conv5_b = nn.Conv2d(number_f, 3, 3, 1, 1, bias=True)

        self.e_conv6 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv6_a = nn.Conv2d(number_f, 3, 3, 1, 1, bias=True)
        self.e_conv6_b = nn.Conv2d(number_f, 3, 3, 1, 1, bias=True)

        self.e_conv7 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv7_a = nn.Conv2d(number_f, 3, 3, 1, 1, bias=True)
        self.e_conv7_b = nn.Conv2d(number_f, 3, 3, 1, 1, bias=True)
        if LIGHT_FLAG:
            self.Conv = nn.ModuleList([ConvBNReLU(3 * 8, 3 * 8),
                                       ConvBNReLU(3 * 8, 3 * 8, dilation=2),
                                       ConvBNReLU(3 * 8, 3 * 8, dilation=3)])
            self.Conv1 = nn.ModuleList([ConvBNReLU(3 * 9, 3 * 9),
                                        ConvBNReLU(3 * 9, 3 * 9, dilation=2),
                                        ConvBNReLU(3 * 9, 3 * 9, dilation=3)])
            self.CBAMLayer = CBAMLayer(3 * 9)
        else:
            self.Conv1 = nn.ModuleList([ConvBNReLU(3 * 9, 3 * 9),
                                        ConvBNReLU(3 * 9, 3 * 9, dilation=2),
                                        ConvBNReLU(3 * 9, 3 * 9, dilation=3)])
            self.CBAMLayer = CBAMLayer(3 * 9)

        
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, xo, bitplane):
        
        if TAIL_FLAG:
            if LIGHT_FLAG:
                for i, l in enumerate(self.Conv):
                    bitplane = l(bitplane)
                xo1 = torch.cat((xo, bitplane), dim=1)
                xo1 = self.CBAMLayer(xo1)
                for i, l in enumerate(self.Conv1):
                    xo1 = l(xo1)
            else:
                xo1 = torch.cat((xo, bitplane), dim=1)
                xo1 = self.CBAMLayer(xo1)
                for i, l in enumerate(self.Conv1):
                    xo1 = l(xo1)

        

        x1 = self.relu(self.e_conv1(xo1))
        x1_a = self.tanh(self.e_conv1_a(x1))
        x1_b = self.sigmoid(self.e_conv1_a(x1)) * 0.5 + 0.5

        x2 = self.relu(self.e_conv2(x1))
        x2_a = self.tanh(self.e_conv2_a(x2))
        x2_b = self.sigmoid(self.e_conv2_b(x2)) * 0.5 + 0.5

        x3 = self.relu(self.e_conv3(x2))
        x3_a = self.tanh(self.e_conv3_a(x3))
        x3_b = self.sigmoid(self.e_conv3_b(x3)) * 0.5 + 0.5

        x4 = self.relu(self.e_conv4(x3))
        x4_a = self.tanh(self.e_conv4_a(x4))
        x4_b = self.sigmoid(self.e_conv4_b(x4)) * 0.5 + 0.5

        x5 = self.relu(self.e_conv5(x4))
        x5_a = self.tanh(self.e_conv5_a(x5))
        x5_b = self.sigmoid(self.e_conv5_b(x5)) * 0.5 + 0.5

        x6 = self.relu(self.e_conv6(x5))
        x6_a = self.tanh(self.e_conv6_a(x6))
        x6_b = self.sigmoid(self.e_conv6_b(x6)) * 0.5 + 0.5

        x7 = self.relu(self.e_conv7(x6))
        x7_a = self.tanh(self.e_conv7_a(x7))
        x7_b = self.sigmoid(self.e_conv7_b(x7)) * 0.5 + 0.5

        xr = torch.cat([x1_a, x2_a, x3_a, x4_a, x5_a, x6_a, x7_a], dim=1)  # , x6_a, x7_a
        xr1 = torch.cat([x1_b, x2_b, x3_b, x4_b, x5_b, x6_b, x7_b], dim=1)  # , x6_b, x7_b

        

        for i in np.arange(7):
            
            xo = xo + xr[:, 3 * i:3 * i + 3, :, :] * 1 / (
                    1 + torch.exp(-10 * (-xo + xr1[:, 3 * i:3 * i + 3, :, :] - 0.1))) * xo * (
                         xr1[:, 3 * i:3 * i + 3, :, :] - xo) * (1 / xr1[:, 3 * i:3 * i + 3, :, :])

       
        return xo, xr, xr1


class CBAMLayer(nn.Module):
    def __init__(self, channel, reduction=4, spatial_kernel=7):
        super(CBAMLayer, self).__init__()

        
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

      
        self.mlp = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            # nn.Linear(channel // reduction, channel,bias=False)
            nn.Conv2d(channel // reduction, channel, 1, bias=False)
        )

       
        self.conv = nn.Conv2d(2, 1, kernel_size=spatial_kernel,
                              padding=spatial_kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out = self.mlp(self.max_pool(x))
        avg_out = self.mlp(self.avg_pool(x))
        channel_out = self.sigmoid(max_out + avg_out)
        x = channel_out * x

        max_out, _ = torch.max(x, dim=1, keepdim=True)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        spatial_out = self.sigmoid(self.conv(torch.cat([max_out, avg_out], dim=1)))
        x = spatial_out * x
        return x


class AttentionTail(nn.Module):
    def __init__(self, channels: int):
        super(AttentionTail, self).__init__()

        self._conv0 = nn.Conv2d(channels, channels, kernel_size=7, padding=3)
        self._conv1 = nn.Conv2d(channels, channels, kernel_size=5, padding=2)
        self._conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

        self._gelu = nn.GELU()

    def forward(self, x: torch.Tensor):
       
        attention = self._gelu(self._conv0(x))
        attention = self._gelu(self._conv1(attention))
        attention = torch.sigmoid(self._conv2(attention))
       
        return x * attention


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()

        padding = kernel_size // 2 if dilation == 1 else dilation
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation, bias=False)
        self.silu = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.silu(self.conv(x))


class bitenhanced(nn.Module):
    def __init__(self):
        super(bitenhanced, self).__init__()
        self.light_net = light_net()
        self.denoise = denoise_net()

        

    def forward(self, xo, bitplane):
        
        x_light, xr, xr1, x7 = self.light_net(xo, bitplane)

        
        x_out = self.denoise(x_light.detach(), xo, bitplane, x7.detach())
        return x_light, xr, xr1, x_out
