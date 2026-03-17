import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from cliffordlayers.nn.modules.cliffordconv import CliffordConv2d
from cliffordlayers.nn.modules.batchnorm import CliffordBatchNorm2d
from einops import rearrange
from termcolor import colored

try:
    from spatial_correlation_sampler import spatial_correlation_sample
except ImportError as e:
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings("default", category=ImportWarning)
        warnings.warn(
            "failed to load custom correlation module" "which is needed for FlowNetC",
            ImportWarning,
        )
        
class CliffordUpsample(nn.Module):
    def __init__(self, scale_factor=2, mode='nearest'):
        super().__init__()
        
        self.upsample = nn.Upsample(scale_factor=scale_factor, mode=mode)

    def forward(self, x):
        """Upsample Clifford features while preserving blade structure
        Args:
            x: (batch, channels, H, W, blades)
        Returns:
            (batch, channels, scale_factor * H, scale_factor * W, blades)
        """
        k = x.shape[-1]
        x = rearrange(x, 'b c h w k -> b (c k) h w')
        x = self.upsample(x)
        x = rearrange(x, 'b (c k) h w -> b c h w k', k=k)
        return x 
    

class CliffordDeconv(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size=3, padding=1, bias=False, 
                 g=[1, 1], scale_factor=2, mode='nearest'):
        super().__init__()
        
        self.upsample = CliffordUpsample(scale_factor=scale_factor, mode=mode)
        self.conv = CliffordConv2d(
            g,
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            bias=False,
        )

    def forward(self, x):
        x = self.upsample(x)
        return self.conv(x)


def conv(batchNorm, in_planes, out_planes, kernel_size=3, stride=1, clifford=False, g=[1, 1]):
    if batchNorm and not clifford:
        return nn.Sequential(
            nn.Conv2d(
                in_planes,
                out_planes,
                kernel_size=kernel_size,
                stride=stride,
                padding=(kernel_size - 1) // 2,
                bias=False,
            ),
            nn.BatchNorm2d(out_planes),
            nn.LeakyReLU(0.1, inplace=True),
        )
    elif not batchNorm and not clifford:
        return nn.Sequential(
            nn.Conv2d(
                in_planes,
                out_planes,
                kernel_size=kernel_size,
                stride=stride,
                padding=(kernel_size - 1) // 2,
                bias=True,
            ),
            nn.LeakyReLU(0.1, inplace=True),
        )
    elif batchNorm and clifford:
        return nn.Sequential(
            CliffordConv2d(
                g,
                in_planes,
                out_planes,
                kernel_size=kernel_size,
                stride=stride,
                padding=(kernel_size - 1) // 2,
                bias=False,
            ),
            CliffordBatchNorm2d(g, out_planes, eps=1e-3),
            nn.LeakyReLU(0.1, inplace=True),
        )
    elif not batchNorm and clifford:
        return nn.Sequential(
            CliffordConv2d(
                g,
                in_planes,
                out_planes,
                kernel_size=kernel_size,
                stride=stride,
                padding=(kernel_size - 1) // 2,
                bias=True,
            ),
            nn.LeakyReLU(0.1, inplace=True),
        )


def predict_flow(in_planes, clifford=False, g=[1, 1]):
    if not clifford:
        return nn.Conv2d(in_planes, 2, kernel_size=3, stride=1, padding=1, bias=False)
    return CliffordConv2d(g, in_planes, 1, kernel_size=3, stride=1, padding=1, bias=False)


def deconv(in_planes, out_planes, clifford=False, g=[1, 1]):
    if not clifford:
        return nn.Sequential(
            nn.ConvTranspose2d(
                in_planes, out_planes, kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.LeakyReLU(0.1, inplace=True),
        )
    return nn.Sequential(
            CliffordDeconv(
                in_planes, out_planes, kernel_size=3, padding=1, bias=False, g=g, scale_factor=2, mode='nearest'
            ),
            nn.LeakyReLU(0.1, inplace=True),
        )


def correlate(input1, input2):
    out_corr = spatial_correlation_sample(
        input1,
        input2,
        kernel_size=1,
        patch_size=21,
        stride=1,
        padding=0,
        dilation_patch=2,
    )
    # collate dimensions 1 and 2 in order to be treated as a
    # regular 4D tensor
    b, ph, pw, h, w = out_corr.size()
    out_corr = out_corr.view(b, ph * pw, h, w) / input1.size(1)
    return F.leaky_relu_(out_corr, 0.1)


def correlate_clifford(input1, input2):
    """Compute correlation for each blade separately and concatenate results
    Args:
        input1: (batch_size, channels, H, W, blades)
        input2: (batch_size, channels, H, W, blades)
    """
    bs, c, h, w, blades = input1.shape
    corr_outputs = []

    # Compute correlation for each blade
    for k in range(blades):
        in1_blade = input1[..., k].contiguous()  # [B, C, H, W]
        in2_blade = input2[..., k].contiguous()

        # Compute spatial correlation for particular blade
        out_corr = spatial_correlation_sample(
            in1_blade,
            in2_blade,
            kernel_size=1,
            patch_size=21,
            stride=1,
            padding=0,
            dilation_patch=2,
        )
        
        b, ph, pw, h, w = out_corr.size()
        out_corr = out_corr.view(b, ph * pw, h, w) / input1.size(1)
        corr_outputs.append(out_corr.unsqueeze(-1))

    # Concatenate all blade correlations
    out = torch.cat(corr_outputs, dim=-1)
    return F.leaky_relu_(out, 0.1)


def crop_like(input, target, clifford=False):
    if input.size()[2:] == target.size()[2:]:
        return input
    elif not clifford:
        return input[:, :, : target.size(2), : target.size(3)]
    else:
        return input[:, :, : target.size(2), : target.size(3), :]


def beautiful_int(i):
    i = str(i)
    return ".".join(reversed([i[max(j, 0):j+3] for j in range(len(i) - 3, -3, -3)]))

# Count parameters of the model
def model_num_params(model, verbose_all=True, verbose_only_learnable=False):
    sum_params = 0
    sum_learnable_params = 0
    for param in model.named_parameters():
        num_params = np.prod(param[1].shape)
        if verbose_all or (verbose_only_learnable and param[1].requires_grad):
            print(
                colored(
                    '{: <42} ~  {: <9} params ~ grad: {}'.format(
                        param[0],
                        beautiful_int(num_params),
                        param[1].requires_grad,
                    ),
                    {True: "green", False: "red"}[param[1].requires_grad],
                )
            )
        sum_params += num_params
        if param[1].requires_grad:
            sum_learnable_params += num_params
    print(
        f'\nIn total:\n  - {beautiful_int(sum_params)} params\n  - {beautiful_int(sum_learnable_params)} learnable params'
    )
    return sum_params, sum_learnable_params