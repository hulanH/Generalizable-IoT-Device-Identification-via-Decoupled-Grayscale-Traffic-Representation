import torch
import torch.nn as nn
import time
import os

from thop import profile, clever_format

# ====== 模型导入（按需切换）======
from SENet256.SENet256_model import senet34
from MobileNet.mobileNet import MobileNetV2
from VGG.vgg import vgg
from AlexNet.AlexNet_model import AlexNet


# =============================
# 0. 设备 & 基本配置
# =============================
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

num_classes = 55
batch_size = 128
input_size = 28
in_channels = 1

dummy_input = torch.randn(batch_size, in_channels, input_size, input_size).to(device)
dummy_label = torch.randint(0, num_classes, (batch_size,)).to(device)


# =============================
# 1. FLOPs & Params（单独模型）
# =============================
#model_flops = AlexNet(num_classes=num_classes).to(device)
#model_flops = senet34(num_classes=num_classes).to(device)
#model_flops = MobileNetV2(num_classes=num_classes).to(device)
model_flops = vgg(num_classes=num_classes).to(device)
model_flops.eval()

with torch.no_grad():
    flops, params = profile(
        model_flops,
        inputs=(dummy_input,),
        verbose=False
    )
    flops, params = clever_format([flops, params], "%.3f")

print(f"✅ 模型参数量: {params}")
print(f"✅ 模型 FLOPs: {flops}")

del model_flops
torch.cuda.empty_cache()


# =============================
# 2. 模型文件大小
# =============================
model_size_model = vgg(num_classes=num_classes).to(device)
save_path = "SENet_temp.pth"

torch.save(model_size_model.state_dict(), save_path)
model_size = os.path.getsize(save_path) / 1024 / 1024
os.remove(save_path)

print(f"✅ 模型文件大小: {model_size:.2f} MB")

del model_size_model
torch.cuda.empty_cache()


# =============================
# 3. 推理时间测试（Inference Time）
# =============================
model_infer = vgg(num_classes=num_classes).to(device)
model_infer.eval()

# 预热（GPU 必须）
with torch.no_grad():
    for _ in range(10):
        _ = model_infer(dummy_input)

times = []
repeat = 100

with torch.no_grad():
    for _ in range(repeat):
        start = time.time()
        _ = model_infer(dummy_input)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.time()
        times.append(end - start)

total_infer_time = sum(times) * 1000              # 总推理时间（ms）
avg_infer_time_per_sample = total_infer_time / (repeat * batch_size)

print(f"✅ 单样本平均推理时间: {avg_infer_time_per_sample:.4f} ms")


# =============================
# 4. 训练时间测试（Training Time）
# =============================
model_train = vgg(num_classes=num_classes).to(device)
model_train.train()

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model_train.parameters(), lr=1e-3)

# 训练预热
for _ in range(5):
    optimizer.zero_grad()
    output = model_train(dummy_input)
    loss = criterion(output, dummy_label)
    loss.backward()
    optimizer.step()

train_times = []
train_repeat = 50

for _ in range(train_repeat):
    start = time.time()

    optimizer.zero_grad()
    output = model_train(dummy_input)
    loss = criterion(output, dummy_label)
    loss.backward()
    optimizer.step()

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    end = time.time()
    train_times.append(end - start)

total_train_time = sum(train_times) * 1000   # 总训练时间（ms）

print(f"✅ 总体训练时间: {total_train_time:.2f} ms")
print(f"✅ 总体训练时间: {total_train_time / 1000:.2f} s")


# =============================
# 5. 保存结果
# =============================
result_str = (
    f"设备: {device}\n"
    f"输入尺寸: {batch_size} x {in_channels} x {input_size} x {input_size}\n"
    f"参数量: {params}\n"
    f"FLOPs: {flops}\n"
    f"模型大小: {model_size:.2f} MB\n"
    f"单样本平均推理时间: {avg_infer_time_per_sample:.4f} ms\n"
    f"总体训练时间: {total_train_time:.2f} ms\n"
)

with open("VGG_model_analysis.txt", "w", encoding="utf-8") as f:
    f.write(result_str)

print("\n📄 结果已保存")
