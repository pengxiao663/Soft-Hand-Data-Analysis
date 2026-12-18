# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =====================================================
# 1. 路径设置
# =====================================================

PROJECT_DIR = "/home/px/soft_robot_data_mining"

RESULT_DIR = os.path.join(
    PROJECT_DIR, "results"
)

FIGURE_DIR = os.path.join(
    RESULT_DIR, "figures", "feature_ablation"
)

TABLE_DIR = os.path.join(
    RESULT_DIR, "tables"
)

os.makedirs(FIGURE_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)

# =====================================================
# 2. 实验数据
# =====================================================

data = {
    "model": [
        "D_full_features",
        "B_pressure_angle",
        "Persistence",
        "A_pressure_only",
        "C_pressure_velocity"
    ],

    "MAE": [
        0.00011868817940315542,
        0.0005526724708033726,
        0.001370864153917258,
        0.09562735197444756,
        0.09570343606173992
    ],

    "RMSE": [
        0.00015119048233221596,
        0.0008300068487490838,
        0.002620448009110987,
        0.11267677880823612,
        0.11272079062958558
    ],

    "R2": [
        0.9999988526105881,
        0.9999643961588541,
        0.99971870581309,
        -0.09743326591948669,
        -0.10946806892752647
    ]
}

df = pd.DataFrame(data)

# 保存结果表
df.to_csv(
    os.path.join(
        TABLE_DIR,
        "final_feature_ablation_results.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)

# =====================================================
# 3. 绘图参数
# =====================================================

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 11
plt.rcParams["axes.unicode_minus"] = False

models = df["model"].tolist()

x = np.arange(len(models))


# =====================================================
# 4. MAE 对比图
# =====================================================

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(
    x,
    df["MAE"],
    width=0.6
)

ax.set_yscale("log")

ax.set_xticks(x)
ax.set_xticklabels(
    models,
    rotation=20,
    ha="right"
)

ax.set_ylabel("MAE (rad)")
ax.set_title("Feature Ablation: MAE Comparison")

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.4
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "ablation_MAE.png"
    ),
    dpi=600,
    bbox_inches="tight"
)

plt.close()


# =====================================================
# 5. RMSE 对比图
# =====================================================

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(
    x,
    df["RMSE"],
    width=0.6
)

ax.set_yscale("log")

ax.set_xticks(x)
ax.set_xticklabels(
    models,
    rotation=20,
    ha="right"
)

ax.set_ylabel("RMSE (rad)")
ax.set_title("Feature Ablation: RMSE Comparison")

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.4
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "ablation_RMSE.png"
    ),
    dpi=600,
    bbox_inches="tight"
)

plt.close()


# =====================================================
# 6. R2 对比图
# =====================================================

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(
    x,
    df["R2"],
    width=0.6
)

ax.axhline(
    y=0,
    linestyle="--",
    linewidth=1
)

ax.set_xticks(x)
ax.set_xticklabels(
    models,
    rotation=20,
    ha="right"
)

ax.set_ylabel("R²")
ax.set_title("Feature Ablation: R² Comparison")

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.4
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "ablation_R2.png"
    ),
    dpi=600,
    bbox_inches="tight"
)

plt.close()


# =====================================================
# 7. 输出结果
# =====================================================

print("=" * 60)
print("Feature Ablation Experiment Completed")
print("=" * 60)

print(df.to_string(index=False))

print("\nFigures saved to:")
print(FIGURE_DIR)

print("\nResults saved to:")
print(TABLE_DIR)