import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.patches as patches

#  基础风格
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
})

# 读取数据 
csv_path = r"E:\flow_layer\picture\bigTable_combined_metrics.csv"
df = pd.read_csv(csv_path)

df = df[df["Metric"] == "Acc"].copy()

# 修正 Model 名字 
def normalize_model(name):
    if "SENet" in name:
        return "Ours"
    if "AlexNet" in name:
        return "AlexNet"
    if "MobileNet" in name:
        return "MobileNet"
    if "VGG" in name:
        return "VGG"
    return name

df["Model"] = df["Model"].apply(normalize_model)

#  固定顺序 
datasets = ["CIC", "IMC2019", "UNSW2018", "UNSW2019"]

models_layout = [
    ["MobileNet", "VGG"],     # 下半部分
    ["Ours", "AlexNet"]       # 上半部分（Ours 左上）
]

classifiers = ["SVM", "KNN", "RandomForest"]

# 模型外框颜色 
model_border_colors = {
    "Ours": "#d62728",
    "SE-RFE": "#d62728", # 红色（突出本文方法）
    "AlexNet": "#2ca02c",
    "MobileNet": "#1f77b4",
    "VGG": "#4d4d4d"
}

#  拼接 8×8 矩阵 
def build_big_matrix(df_sub):
    mat = np.full((8, 8), np.nan)
    for r, row_models in enumerate(models_layout):
        for c, model in enumerate(row_models):
            for i, train in enumerate(datasets):
                for j, test in enumerate(datasets):
                    val = df_sub[
                        (df_sub["Model"] == model) &
                        (df_sub["TrainSet"] == train) &
                        (df_sub["TestSet"] == test)
                    ]["Value"]
                    if not val.empty:
                        mat[r*4+i, c*4+j] = val.values[0]
    return mat

#  绘图 
fig, axes = plt.subplots(1, 3, figsize=(21, 6), sharey=True)

cmap = sns.color_palette("YlGnBu", as_cmap=True)
vmin, vmax = 0.6, 1.0

for ax, clf in zip(axes, classifiers):

    big_mat = build_big_matrix(df[df["Classifier"] == clf])

    sns.heatmap(
        big_mat,
        ax=ax,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        square=True,
        linewidths=0.3,
        linecolor="white",
        cbar=False,
        annot=True,
        fmt=".4f",
        annot_kws={"fontsize": 10,"fontweight": "bold"}
    )

    ax.set_xticks(np.arange(8) + 0.5)
    ax.set_yticks(np.arange(8) + 0.5)
    ax.set_xticklabels(datasets * 2, rotation=45, ha="right")
    ax.set_yticklabels(datasets * 2, rotation=45)
    ax.invert_yaxis()

    ax.set_title(f"{clf} Classifier", fontweight="bold")
    ax.set_xlabel("Test Set")

    # 模型区域彩色外框 
    for r, row_models in enumerate(models_layout):
        for c, model in enumerate(row_models):
            rect = patches.Rectangle(
                (c*4, r*4),
                4, 4,
                fill=False,
                linewidth=2.2,
                edgecolor=model_border_colors[model]
            )
            ax.add_patch(rect)

axes[0].set_ylabel("Train Set")

# 颜色条
cax = fig.add_axes([0.92, 0.18, 0.015, 0.65])
sm = plt.cm.ScalarMappable(norm=plt.Normalize(vmin, vmax), cmap=cmap)
cbar = fig.colorbar(sm, cax=cax)
cbar.set_label("Accuracy", fontweight="bold")

# 模型布局图注（右下角）
legend_ax = fig.add_axes([0.88, 0.01, 0.10, 0.17])
legend_ax.set_axis_off()

legend_positions = {
    "Ours": (0, 0),
    "AlexNet": (1, 0),
    "MobileNet": (0, 1),
    "VGG": (1, 1)
}

for model, (dx, dy) in legend_positions.items():
    rect = patches.Rectangle(
        (dx*0.5, dy*0.5),
        0.5, 0.5,
        fill=False,
        edgecolor=model_border_colors[model],
        linewidth=1.6
    )
    legend_ax.add_patch(rect)
    legend_ax.text(
        dx*0.5 + 0.25,
        dy*0.5 + 0.25,
        model,
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold"
    )

# 标题移到图注下方 
legend_ax.text(
    0.5, -0.18,
    "Model Layout",
    ha="center",
    va="top",
    fontsize=9
)

legend_ax.set_xlim(0, 1)
legend_ax.set_ylim(0, 1)
legend_ax.invert_yaxis()

#  总标题
# plt.suptitle(
#     "Cross-Dataset Accuracy Heatmaps under Different Classifiers",
#     fontsize=16,
#     fontweight="bold",
#     y=1.05
# )

# 布局
plt.subplots_adjust(
    left=0.05,
    right=0.88,
    top=0.90,
    bottom=0.10,
    wspace=0.08
)

#  保存
output_base = r"E:\flow_layer\picture\NEW\CrossDataset_Accuracy_Heatmaps_ftsz10"

plt.savefig(output_base + ".pdf", format="pdf", bbox_inches="tight")
plt.savefig(output_base + ".png", format="png", dpi=600, bbox_inches="tight")

plt.show()
