import torch.nn as nn
import torch


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channel, out_channel, stride=1, downsample=None, **kwargs):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channel, out_channels=out_channel,
                               kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channel)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(in_channels=out_channel, out_channels=out_channel,
                               kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channel)
        self.downsample = downsample

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(out_channel, out_channel // 16, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(out_channel // 16, out_channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        identity = x
        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        original_out = out
        b, c, _, _ = out.size()
        out = self.avg_pool(out).view(b, c)

        out = self.fc(out).view(b, c, 1, 1)
        out = out * original_out

        out += identity
        out = self.relu(out)
        return out

class SENet(nn.Module):

    def __init__(self,
                 block,
                 blocks_num,
                 num_classes=1000,
                 groups=1,
                 width_per_group=64):
        super(SENet, self).__init__()
        self.in_channel = 64

        self.groups = groups
        self.width_per_group = width_per_group

        self.feature_extraction = nn.Sequential(
            nn.Conv2d(1, self.in_channel, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(self.in_channel),
            nn.ReLU(inplace=True),
            self._make_layer(block, 64, blocks_num[0]),
            self._make_layer(block, 128, blocks_num[1], stride=2),
            self._make_layer(block, 256, blocks_num[2], stride=2),
            nn.AdaptiveAvgPool2d((1, 1))  # output size = (1, 1)
        )

        self.classification = nn.Linear(256 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def _make_layer(self, block, channel, block_num, stride=1):
        downsample = None
        if stride != 1 or self.in_channel != channel * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channel, channel * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(channel * block.expansion))

        layers = []
        layers.append(block(self.in_channel,
                            channel,
                            downsample=downsample,
                            stride=stride,
                            groups=self.groups,
                            width_per_group=self.width_per_group))
        self.in_channel = channel * block.expansion

        for _ in range(1, block_num):
            layers.append(block(self.in_channel,
                                channel,
                                groups=self.groups,
                                width_per_group=self.width_per_group))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.feature_extraction(x)
        x = torch.flatten(x, 1)
        x = self.classification(x)
        return x


def senet34(num_classes=1000):
    return SENet(BasicBlock, [3, 4, 6], num_classes=num_classes)





# def print_networks(model, verbose):
#     """Print the total number of parameters in the network and (if verbose) network architecture
#     Parameters:
#         model (torch.nn.Module): 要打印的PyTorch模型
#         verbose (bool): 是否打印模型的网络结构
#     """
#     # 打印模型总参数数量
#     num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
#     print(f"Number of trainable parameters in the model: {num_params}, {num_params / 1e6:.3f} M")
#     # 如果需要，打印模型的网络结构
#     if verbose:
#         print(model)

img = torch.randn(32, 1, 28, 28)
print(img.shape)
net = senet34(num_classes=25)
img = net(img)
print(img.shape)

