import os
import glob
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =====================================================
# 1. 路径配置
# =====================================================

BASE_DIR = "/home/px/soft_robot_data_mining"

DATA_DIR = os.path.join(
    BASE_DIR, "data", "processed", "extracted"
)

FIG_DIR = os.path.join(
    BASE_DIR, "results", "figures"
)

TABLE_DIR = os.path.join(
    BASE_DIR, "results", "tables"
)

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)

# 使用英文绘图标签，避免 Ubuntu 缺少中文字体
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


# =====================================================
# 2. 查找数据文件
# =====================================================

csv_files = sorted(
    glob.glob(os.path.join(DATA_DIR, "*.csv"))
)

if len(csv_files) != 13:
    print(f"警告：预期13个CSV文件，实际找到{len(csv_files)}个")

if not csv_files:
    raise FileNotFoundError("没有找到CSV文件")


# =====================================================
# 3. 定义字段
# =====================================================

joint_cols = [
    f"q{i}_rad" for i in range(1, 6)
]

velocity_cols = [
    f"qd{i}_rads" for i in range(1, 6)
]

actual_pressure_cols = [
    f"p{i}{j}_Pa"
    for i in range(1, 6)
    for j in range(1, 3)
]

desired_pressure_cols = [
    f"p{i}{j}_d_Pa"
    for i in range(1, 6)
    for j in range(1, 3)
]

input_cols = (
    actual_pressure_cols
    + ["beta_rad", "mE_kg"]
)


# =====================================================
# 4. 读取全部数据
# =====================================================

data_dict = {}

for path in csv_files:

    name = os.path.basename(path)

    df = pd.read_csv(path)

    data_dict[name] = df

    print(
        f"{name}: {df.shape}"
    )


# =====================================================
# 5. 时间采样间隔分析
# =====================================================

sampling_results = []

for name, df in data_dict.items():

    dt = df["time_s"].diff().dropna()

    sampling_results.append({

        "filename": name,

        "sample_count": len(df),

        "mean_dt_s": dt.mean(),

        "median_dt_s": dt.median(),

        "std_dt_s": dt.std(),

        "estimated_frequency_Hz": (
            1 / dt.median()
            if dt.median() > 0 else np.nan
        ),

        "duration_s": (
            df["time_s"].iloc[-1]
            - df["time_s"].iloc[0]
        )

    })


sampling_df = pd.DataFrame(sampling_results)

sampling_df.to_csv(
    os.path.join(TABLE_DIR, "sampling_analysis.csv"),
    index=False,
    encoding="utf-8-sig"
)


# =====================================================
# 6. 关节角度描述性统计
# =====================================================

joint_stats = []

for name, df in data_dict.items():

    for col in joint_cols:

        joint_stats.append({

            "filename": name,

            "joint": col,

            "mean": df[col].mean(),

            "std": df[col].std(),

            "min": df[col].min(),

            "max": df[col].max(),

            "median": df[col].median()

        })


joint_stats_df = pd.DataFrame(joint_stats)

joint_stats_df.to_csv(
    os.path.join(TABLE_DIR, "joint_statistics.csv"),
    index=False,
    encoding="utf-8-sig"
)


# =====================================================
# 7. 压力描述性统计
# =====================================================

pressure_stats = []

for name, df in data_dict.items():

    for col in actual_pressure_cols:

        pressure_stats.append({

            "filename": name,

            "pressure": col,

            "mean": df[col].mean(),

            "std": df[col].std(),

            "min": df[col].min(),

            "max": df[col].max()

        })


pressure_stats_df = pd.DataFrame(pressure_stats)

pressure_stats_df.to_csv(
    os.path.join(TABLE_DIR, "pressure_statistics.csv"),
    index=False,
    encoding="utf-8-sig"
)


# =====================================================
# 8. 读取系统辨识数据
# =====================================================

identification_name = (
    "orientation_0deg_payload_0g_identification.csv"
)

if identification_name not in data_dict:
    raise FileNotFoundError("缺少 identification 数据")

identification_df = data_dict[identification_name]


# =====================================================
# 9. 图1：五个关节角度时间变化曲线
# =====================================================

fig, axes = plt.subplots(
    5, 1,
    figsize=(12, 12),
    sharex=True
)

for i, col in enumerate(joint_cols):

    axes[i].plot(
        identification_df["time_s"],
        identification_df[col],
        linewidth=0.7
    )

    axes[i].set_ylabel(col)

    axes[i].grid(True, alpha=0.3)


axes[-1].set_xlabel("Time (s)")

fig.suptitle(
    "Joint Angles over Time - Identification Data"
)

plt.tight_layout()

plt.savefig(
    os.path.join(FIG_DIR, "01_joint_angles_time.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =====================================================
# 10. 图2：五个关节角速度时间变化曲线
# =====================================================

fig, axes = plt.subplots(
    5, 1,
    figsize=(12, 12),
    sharex=True
)

for i, col in enumerate(velocity_cols):

    axes[i].plot(
        identification_df["time_s"],
        identification_df[col],
        linewidth=0.7
    )

    axes[i].set_ylabel(col)

    axes[i].grid(True, alpha=0.3)


axes[-1].set_xlabel("Time (s)")

fig.suptitle(
    "Joint Velocities over Time - Identification Data"
)

plt.tight_layout()

plt.savefig(
    os.path.join(FIG_DIR, "02_joint_velocities_time.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =====================================================
# 11. 图3：十路实际压力变化
# =====================================================

fig, axes = plt.subplots(
    5, 1,
    figsize=(12, 12),
    sharex=True
)

for i in range(5):

    col1 = f"p{i+1}1_Pa"
    col2 = f"p{i+1}2_Pa"

    axes[i].plot(
        identification_df["time_s"],
        identification_df[col1],
        label=col1,
        linewidth=0.6
    )

    axes[i].plot(
        identification_df["time_s"],
        identification_df[col2],
        label=col2,
        linewidth=0.6
    )

    axes[i].set_ylabel("Pressure (Pa)")

    axes[i].legend(loc="upper right", fontsize=8)

    axes[i].grid(True, alpha=0.3)


axes[-1].set_xlabel("Time (s)")

fig.suptitle(
    "Actual Pressure over Time - Identification Data"
)

plt.tight_layout()

plt.savefig(
    os.path.join(FIG_DIR, "03_actual_pressure_time.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =====================================================
# 12. 图4：关节角度相关性热力图
# =====================================================

corr_cols = (
    joint_cols
    + velocity_cols
    + actual_pressure_cols
)

corr = identification_df[corr_cols].corr()

fig, ax = plt.subplots(figsize=(13, 11))

im = ax.imshow(
    corr,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

ax.set_xticks(range(len(corr_cols)))
ax.set_yticks(range(len(corr_cols)))

ax.set_xticklabels(
    corr_cols,
    rotation=90,
    fontsize=7
)

ax.set_yticklabels(
    corr_cols,
    fontsize=7
)

fig.colorbar(im, ax=ax, label="Correlation")

ax.set_title(
    "Correlation Matrix - Identification Data"
)

plt.tight_layout()

plt.savefig(
    os.path.join(FIG_DIR, "04_correlation_heatmap.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =====================================================
# 13. 图5：不同工况下的关节角度分布
# =====================================================

test_files = [
    path for name, path in
    [(os.path.basename(p), p) for p in csv_files]
    if name.endswith("_test.csv")
]

condition_data = []

for path in test_files:

    name = os.path.basename(path)

    df = pd.read_csv(path)

    for col in joint_cols:

        condition_data.append({

            "filename": name,

            "joint": col,

            "mean": df[col].mean(),

            "std": df[col].std()

        })


condition_df = pd.DataFrame(condition_data)

condition_df.to_csv(
    os.path.join(TABLE_DIR, "condition_joint_statistics.csv"),
    index=False,
    encoding="utf-8-sig"
)


# 绘制 q1 的不同工况均值

q1_data = condition_df[
    condition_df["joint"] == "q1_rad"
].copy()

fig, ax = plt.subplots(figsize=(13, 6))

ax.bar(
    q1_data["filename"],
    q1_data["mean"]
)

ax.set_ylabel("Mean q1 (rad)")

ax.set_title(
    "Mean Joint Angle q1 under Different Conditions"
)

ax.tick_params(
    axis="x",
    rotation=70,
    labelsize=8
)

ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(FIG_DIR, "05_condition_q1_comparison.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =====================================================
# 14. 图6：实际压力与期望压力对比
# =====================================================

fig, axes = plt.subplots(
    5, 1,
    figsize=(12, 12),
    sharex=True
)

for i in range(5):

    actual_col = f"p{i+1}1_Pa"
    desired_col = f"p{i+1}1_d_Pa"

    axes[i].plot(
        identification_df["time_s"],
        identification_df[actual_col],
        label="Actual",
        linewidth=0.7
    )

    axes[i].plot(
        identification_df["time_s"],
        identification_df[desired_col],
        label="Desired",
        linewidth=0.7,
        alpha=0.8
    )

    axes[i].set_ylabel("Pressure (Pa)")

    axes[i].legend()

    axes[i].grid(True, alpha=0.3)


axes[-1].set_xlabel("Time (s)")

fig.suptitle(
    "Actual vs Desired Pressure"
)

plt.tight_layout()

plt.savefig(
    os.path.join(FIG_DIR, "06_actual_vs_desired_pressure.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =====================================================
# 15. 输出分析结果
# =====================================================

print("\n" + "=" * 70)

print("EDA 分析完成")

print("=" * 70)

print("\n时间采样统计：")

print(sampling_df.to_string(index=False))

print("\n关节角度统计：")

print(
    joint_stats_df[
        joint_stats_df["filename"] == identification_name
    ].to_string(index=False)
)

print("\n生成的图片目录：")

print(FIG_DIR)

print("\n生成的统计表目录：")

print(TABLE_DIR)