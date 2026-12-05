
import torch
import torch.nn as nn


class MultiScaleConv(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_sizes=(3, 5, 7),
        dilations=(1, 2, 3)
    ):
        super().__init__()

        assert len(kernel_sizes) == len(dilations)

        n = len(kernel_sizes)

        # Allocate output channels across branches
        branch_channels = [out_channels // n] * n
        branch_channels[-1] += out_channels % n

        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    branch_channels[i],
                    kernel_size=k,
                    dilation=d,
                    padding=d * (k - 1) // 2,
                    bias=False
                ),
                nn.BatchNorm2d(branch_channels[i]),
                nn.ReLU(inplace=True)
            )
            for i, (k, d) in enumerate(
                zip(kernel_sizes, dilations)
            )
        ])

        self.fusion = nn.Sequential(
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        features = [branch(x) for branch in self.branches]

        x = torch.cat(features, dim=1)

        return self.fusion(x)

