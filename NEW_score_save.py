from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import numpy as np
import pandas as pd
import os

DATA = "IMC2019"
MODEL = "SENet512"

data = np.load(rf"E:\flow_layer\featureExtra\{MODEL}\data_{MODEL}_{DATA}.npy")
label = np.load(rf"E:\flow_layer\featureExtra\{MODEL}\label_{MODEL}_{DATA}.npy")

X = data
y = label

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# =========================
# 2. 定义模型列表
# =========================
models = {
    #"KNN": KNeighborsClassifier(n_neighbors=3),
    "SVM": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)
    # ,
    # "DecisionTree": DecisionTreeClassifier(criterion="gini", max_depth=10, random_state=42),
    # "RandomForest": RandomForestClassifier(
    #     n_estimators=10, criterion="gini", max_depth=None,
    #     min_samples_split=2, random_state=42
    # ),
}

# =========================
# 3. 训练 + 计算指标
# =========================
results = []

for name, model in models.items():
    print(f"\n===== Training {name} =====")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    print(f"Model: {name}")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall: {rec:.4f}")
    print(f"  F1 Score: {f1:.4f}")

    results.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1 Score": round(f1, 4)
    })

# =========================
# 4. 保存结果到 CSV 文件
# =========================
save_dir = rf"E:\flow_layer\score\{MODEL}"
os.makedirs(save_dir, exist_ok=True)

save_path = os.path.join(save_dir, f"{MODEL}_model_metrics_{DATA}.csv")

df = pd.DataFrame(results)
df.to_csv(save_path, index=False, encoding="utf-8-sig")

print(f"\n✅ 所有模型评估结果已保存到: {save_path}")
print(df)
