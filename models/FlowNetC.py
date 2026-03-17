import torch
import torch.nn as nn
from torch.nn.init import kaiming_normal_, constant_
from .utils import conv, predict_flow, deconv, crop_like, correlate, correlate_clifford, CliffordDeconv
from cliffordlayers.nn.modules.cliffordconv import CliffordConv2d
from cliffordlayers.nn.modules.batchnorm import CliffordBatchNorm2d


class FlowNetC(nn.Module):
    def __init__(self, batchNorm=True, clifford=False, g=[1,1]):
        super(FlowNetC, self).__init__()

        self.batchNorm = batchNorm
        self.clifford = clifford
        self.conv1 = conv(self.batchNorm, 3, 64, kernel_size=7, stride=2, clifford=clifford, g=g)
        self.conv2 = conv(self.batchNorm, 64, 128, kernel_size=5, stride=2, clifford=clifford, g=g)
        self.conv3 = conv(self.batchNorm, 128, 256, kernel_size=5, stride=2, clifford=clifford, g=g)
        self.conv_redir = conv(self.batchNorm, 256, 32, kernel_size=1, stride=1, clifford=clifford, g=g)

        self.conv3_1 = conv(self.batchNorm, 473, 256, clifford=clifford, g=g)
        self.conv4 = conv(self.batchNorm, 256, 512, stride=2, clifford=clifford, g=g)
        self.conv4_1 = conv(self.batchNorm, 512, 512, clifford=clifford, g=g)
        self.conv5 = conv(self.batchNorm, 512, 512, stride=2, clifford=clifford, g=g)
        self.conv5_1 = conv(self.batchNorm, 512, 512, clifford=clifford, g=g)
        self.conv6 = conv(self.batchNorm, 512, 1024, stride=2, clifford=clifford, g=g)
        self.conv6_1 = conv(self.batchNorm, 1024, 1024, clifford=clifford, g=g)

        if not clifford:
            self.deconv5 = deconv(1024, 512, clifford=clifford, g=g)
            self.deconv4 = deconv(1026, 256, clifford=clifford, g=g)
            self.deconv3 = deconv(770, 128, clifford=clifford, g=g)
            self.deconv2 = deconv(386, 64, clifford=clifford, g=g)
        else:
            self.deconv5 = deconv(1024, 512, clifford=clifford, g=g)
            self.deconv4 = deconv(1025, 256, clifford=clifford, g=g)
            self.deconv3 = deconv(769, 128, clifford=clifford, g=g)
            self.deconv2 = deconv(385, 64, clifford=clifford, g=g)

        if not clifford:
            self.predict_flow6 = predict_flow(1024, clifford=clifford, g=g)
            self.predict_flow5 = predict_flow(1026, clifford=clifford, g=g)
            self.predict_flow4 = predict_flow(770, clifford=clifford, g=g)
            self.predict_flow3 = predict_flow(386, clifford=clifford, g=g)
            self.predict_flow2 = predict_flow(194, clifford=clifford, g=g)
        else:
            self.predict_flow6 = predict_flow(1024, clifford=clifford, g=g)
            self.predict_flow5 = predict_flow(1025, clifford=clifford, g=g)
            self.predict_flow4 = predict_flow(769, clifford=clifford, g=g)
            self.predict_flow3 = predict_flow(385, clifford=clifford, g=g)
            self.predict_flow2 = predict_flow(193, clifford=clifford, g=g)
        
        if not clifford:
            self.upsampled_flow6_to_5 = nn.ConvTranspose2d(2, 2, 4, 2, 1, bias=False)
            self.upsampled_flow5_to_4 = nn.ConvTranspose2d(2, 2, 4, 2, 1, bias=False)
            self.upsampled_flow4_to_3 = nn.ConvTranspose2d(2, 2, 4, 2, 1, bias=False)
            self.upsampled_flow3_to_2 = nn.ConvTranspose2d(2, 2, 4, 2, 1, bias=False)
        else:
            self.upsampled_flow6_to_5 = CliffordDeconv(1, 1, kernel_size=3, padding=1, bias=False, 
                                                       g=g, scale_factor=2, mode='nearest')
            self.upsampled_flow5_to_4 = CliffordDeconv(1, 1, kernel_size=3, padding=1, bias=False, 
                                                       g=g, scale_factor=2, mode='nearest')
            self.upsampled_flow4_to_3 = CliffordDeconv(1, 1, kernel_size=3, padding=1, bias=False, 
                                                       g=g, scale_factor=2, mode='nearest')
            self.upsampled_flow3_to_2 = CliffordDeconv(1, 1, kernel_size=3, padding=1, bias=False, 
                                                       g=g, scale_factor=2, mode='nearest')

        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                kaiming_normal_(m.weight, 0.1)
                if m.bias is not None:
                    constant_(m.bias, 0)
            elif isinstance(m, CliffordConv2d):
                for w in m.weight:
                    kaiming_normal_(w, 0.1)
                if m.bias is not None:
                    constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, CliffordBatchNorm2d):
                constant_(m.weight, 1)
                constant_(m.bias, 0)

    def forward(self, x):
        x1 = x[:, :3]
        x2 = x[:, 3:]

        out_conv1a = self.conv1(x1)
        out_conv2a = self.conv2(out_conv1a)
        out_conv3a = self.conv3(out_conv2a)

        out_conv1b = self.conv1(x2)
        out_conv2b = self.conv2(out_conv1b)
        out_conv3b = self.conv3(out_conv2b)

        out_conv_redir = self.conv_redir(out_conv3a)
        if not self.clifford:
            out_correlation = correlate(out_conv3a, out_conv3b)
        else:
            out_correlation = correlate_clifford(out_conv3a, out_conv3b)

        in_conv3_1 = torch.cat([out_conv_redir, out_correlation], dim=1)

        out_conv3 = self.conv3_1(in_conv3_1)
        out_conv4 = self.conv4_1(self.conv4(out_conv3))
        out_conv5 = self.conv5_1(self.conv5(out_conv4))
        out_conv6 = self.conv6_1(self.conv6(out_conv5))

        flow6 = self.predict_flow6(out_conv6)
        flow6_up = crop_like(self.upsampled_flow6_to_5(flow6), out_conv5, clifford=self.clifford)
        out_deconv5 = crop_like(self.deconv5(out_conv6), out_conv5, clifford=self.clifford)
        
        concat5 = torch.cat((out_conv5, out_deconv5, flow6_up), 1)
        flow5 = self.predict_flow5(concat5)
        flow5_up = crop_like(self.upsampled_flow5_to_4(flow5), out_conv4, clifford=self.clifford)
        out_deconv4 = crop_like(self.deconv4(concat5), out_conv4, clifford=self.clifford)

        concat4 = torch.cat((out_conv4, out_deconv4, flow5_up), 1)
        flow4 = self.predict_flow4(concat4)
        flow4_up = crop_like(self.upsampled_flow4_to_3(flow4), out_conv3, clifford=self.clifford)
        out_deconv3 = crop_like(self.deconv3(concat4), out_conv3, clifford=self.clifford)

        concat3 = torch.cat((out_conv3, out_deconv3, flow4_up), 1)
        flow3 = self.predict_flow3(concat3)
        flow3_up = crop_like(self.upsampled_flow3_to_2(flow3), out_conv2a, clifford=self.clifford)
        out_deconv2 = crop_like(self.deconv2(concat3), out_conv2a, clifford=self.clifford)

        concat2 = torch.cat((out_conv2a, out_deconv2, flow3_up), 1)
        flow2 = self.predict_flow2(concat2)

        if self.training:
            return flow2, flow3, flow4, flow5, flow6
        else:
            return flow2

    def weight_parameters(self):
        return [param for name, param in self.named_parameters() if "weight" in name]

    def bias_parameters(self):
        return [param for name, param in self.named_parameters() if "bias" in name]