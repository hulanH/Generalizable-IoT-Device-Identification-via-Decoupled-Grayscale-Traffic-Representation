from torchvision.models import vgg16
import torch
import torch.nn as nn

def vgg(num_classes=27):
    model = vgg16(weights=None)

    # 改灰度输入
    model.features[0] = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1)

    # 删除第4、5个 MaxPool
    features = []
    pool_count = 0
    for layer in model.features:
        if isinstance(layer, nn.MaxPool2d):
            pool_count += 1
            if pool_count >= 4:
                continue
        features.append(layer)
    model.features = nn.Sequential(*features)

    # ❌ 不再做强制 avgpool
    model.avgpool = nn.Identity()

    # 动态计算 Flattened size
    with torch.no_grad():
        dummy = torch.zeros(1, 1, 28, 28)
        feat = model.features(dummy)
        flattened_size = feat.view(1, -1).size(1)
        print(f"🟩 Flattened size = {flattened_size}")

    # 修改全连接层
    model.classifier[0] = nn.Linear(flattened_size, 4096)
    model.classifier[-1] = nn.Linear(4096, num_classes)

    # 添加 feature_extraction 接口
    model.feature_extraction = model.features
    return model


if __name__ == "__main__":
    net = vgg(num_classes=27)
    x = torch.randn(4, 1, 28, 28)
    y = net(x)
    print("输出维度:", y.shape)
    feat = net.feature_extraction(x)
    print("特征输出形状:", feat.shape)
