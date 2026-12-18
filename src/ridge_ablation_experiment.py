# -*- coding: utf-8 -*-

"""
Ridge 特征消融实验
项目：气动软体机器人关节运动预测

实验目的：
研究压力、关节角度、关节角速度对下一时刻关节角度预测的贡献。

四组特征：
A：实际压力 + 期望压力
B：压力 + 关节角度
C：压力 + 关节角速度
D：压力 + 关节角度 + 关节角速度

训练：
0°、0g identification 数据

数据划分：
按时间顺序 70% / 15% / 15%

测试：
identification 内部测试集
12 个外部测试工况

模型：
Ridge Regression

基准：
Persistence
"""

import os
import warnings

import numpy as np
import pandas as pd
import joblib

from numpy.lib.stride_tricks import sliding_window_view

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. 路径和实验参数
# ============================================================

PROJECT_DIR = "/home/px/soft_robot_data_mining"

DATA_DIR = os.path.join(
    PROJECT_DIR,
    "data",
    "processed",
    "extracted"
)

RESULT_DIR = os.path.join(
    PROJECT_DIR,
    "results"
)

MODEL_DIR = os.path.join(
    RESULT_DIR,
    "models",
    "ridge_ablation"
)

TABLE_DIR = os.path.join(
    RESULT_DIR,
    "tables"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)


IDENTIFICATION_FILE = os.path.join(
    DATA_DIR,
    "orientation_0deg_payload_0g_identification.csv"
)

WINDOW_SIZE = 25

RANDOM_STATE = 42

# 与原始传统机器学习实验保持一致
RIDGE_ALPHA = 1.0


# ============================================================
# 2. 定义特征
# ============================================================

ACTUAL_PRESSURE_COLS = [
    "p11_Pa", "p12_Pa",
    "p21_Pa", "p22_Pa",
    "p31_Pa", "p32_Pa",
    "p41_Pa", "p42_Pa",
    "p51_Pa", "p52_Pa"
]


DESIRED_PRESSURE_COLS = [
    "p11_d_Pa", "p12_d_Pa",
    "p21_d_Pa", "p22_d_Pa",
    "p31_d_Pa", "p32_d_Pa",
    "p41_d_Pa", "p42_d_Pa",
    "p51_d_Pa", "p52_d_Pa"
]


PRESSURE_COLS = (
    ACTUAL_PRESSURE_COLS
    + DESIRED_PRESSURE_COLS
)


JOINT_ANGLE_COLS = [
    "q1_rad",
    "q2_rad",
    "q3_rad",
    "q4_rad",
    "q5_rad"
]


JOINT_VELOCITY_COLS = [
    "qd1_rads",
    "qd2_rads",
    "qd3_rads",
    "qd4_rads",
    "qd5_rads"
]


TARGET_COLS = JOINT_ANGLE_COLS


# 四组消融实验
FEATURE_GROUPS = {

    "A_pressure_only": (
        PRESSURE_COLS
    ),

    "B_pressure_angle": (
        PRESSURE_COLS
        + JOINT_ANGLE_COLS
    ),

    "C_pressure_velocity": (
        PRESSURE_COLS
        + JOINT_VELOCITY_COLS
    ),

    "D_full_features": (
        PRESSURE_COLS
        + JOINT_ANGLE_COLS
        + JOINT_VELOCITY_COLS
    )
}


# 检查特征维度
assert len(PRESSURE_COLS) == 20
assert len(FEATURE_GROUPS["A_pressure_only"]) == 20
assert len(FEATURE_GROUPS["B_pressure_angle"]) == 25
assert len(FEATURE_GROUPS["C_pressure_velocity"]) == 25
assert len(FEATURE_GROUPS["D_full_features"]) == 30


# ============================================================
# 3. 读取数据
# ============================================================

def load_data(file_path, input_cols):

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"找不到数据文件：{file_path}"
        )

    df = pd.read_csv(file_path)

    required_cols = (
        input_cols
        + TARGET_COLS
        + ["time_s"]
    )

    missing_cols = [
        col for col in required_cols
        if col not in df.columns
    ]

    if missing_cols:
        raise ValueError(
            f"数据文件缺少字段：{missing_cols}"
        )

    if df[required_cols].isnull().any().any():
        raise ValueError(
            f"数据文件存在缺失值：{file_path}"
        )

    X = df[input_cols].to_numpy(
        dtype=np.float32
    )

    y = df[TARGET_COLS].to_numpy(
        dtype=np.float32
    )

    return X, y


# ============================================================
# 4. 提取历史窗口统计特征
# ============================================================

def extract_temporal_features(
    X,
    window_size=WINDOW_SIZE
):

    """
    对过去25个采样点提取统计特征。

    每个输入变量提取：
    1. last
    2. mean
    3. std
    4. slope
    5. range

    特征维度：
    原始变量数 × 5
    """

    if len(X) <= window_size:
        raise ValueError(
            "数据长度不足以构建时间窗口。"
        )

    windows = sliding_window_view(
        X,
        window_shape=window_size,
        axis=0
    )[:-1]

    last = windows[:, :, -1]

    mean = np.mean(
        windows,
        axis=2
    )

    std = np.std(
        windows,
        axis=2
    )

    value_range = (
        np.max(windows, axis=2)
        - np.min(windows, axis=2)
    )

    # 线性变化趋势
    t = np.arange(
        window_size,
        dtype=np.float32
    )

    t = t - np.mean(t)

    denominator = np.sum(t ** 2)

    slope = np.sum(
        windows * t.reshape(1, 1, -1),
        axis=2
    ) / denominator

    features = np.concatenate(
        [
            last,
            mean,
            std,
            slope,
            value_range
        ],
        axis=1
    )

    return features.astype(np.float32)


# ============================================================
# 5. 构建数据集
# ============================================================

def build_dataset(X, y):

    features = extract_temporal_features(
        X,
        WINDOW_SIZE
    )

    # 历史窗口使用原始索引：
    # 0 ... 24
    #
    # 第一个预测目标：
    # 原始索引25

    targets = y[WINDOW_SIZE:]

    # Persistence：
    # 使用预测目标前一时刻的关节角度

    persistence = y[
        WINDOW_SIZE - 1:-1
    ]

    assert len(features) == len(targets)
    assert len(targets) == len(persistence)

    return features, targets, persistence


# ============================================================
# 6. 评价指标
# ============================================================

def calculate_metrics(y_true, y_pred):

    mae = mean_absolute_error(
        y_true,
        y_pred,
        multioutput="raw_values"
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred,
            multioutput="raw_values"
        )
    )

    r2 = r2_score(
        y_true,
        y_pred,
        multioutput="raw_values"
    )

    results = []

    for i in range(5):

        results.append({

            "joint": f"q{i + 1}",

            "MAE": float(mae[i]),

            "RMSE": float(rmse[i]),

            "R2": float(r2[i])

        })

    results.append({

        "joint": "MACRO_AVERAGE",

        "MAE": float(np.mean(mae)),

        "RMSE": float(np.mean(rmse)),

        "R2": float(np.mean(r2))

    })

    return results


def evaluate_dataset(
    model_name,
    dataset_name,
    y_true,
    y_pred,
    result_list
):

    metrics = calculate_metrics(
        y_true,
        y_pred
    )

    for item in metrics:

        result_list.append({

            "model": model_name,

            "dataset": dataset_name,

            **item

        })


# ============================================================
# 7. 主实验程序
# ============================================================

def main():

    print("=" * 75)
    print("Ridge 特征消融实验")
    print("=" * 75)

    print("\n实验分组：")

    for group_name, cols in FEATURE_GROUPS.items():

        print(
            f"{group_name:25s}"
            f" 输入变量={len(cols):2d}"
            f" 统计特征={len(cols) * 5:3d}"
        )

    # --------------------------------------------------------
    # 7.1 加载 identification 数据
    # --------------------------------------------------------

    print("\n[1/6] 加载 identification 数据...")

    n = None

    # 先使用完整特征检查数据长度
    X_raw, y_raw = load_data(
        IDENTIFICATION_FILE,
        FEATURE_GROUPS["D_full_features"]
    )

    n = len(X_raw)

    train_end = int(n * 0.70)

    val_end = int(n * 0.85)

    print("总样本数：", n)

    print(
        "训练目标区间：",
        WINDOW_SIZE,
        "至",
        train_end - 1
    )

    print(
        "验证目标区间：",
        train_end,
        "至",
        val_end - 1
    )

    print(
        "内部测试目标区间：",
        val_end,
        "至",
        n - 1
    )

    # --------------------------------------------------------
    # 7.2 读取12个外部测试文件
    # --------------------------------------------------------

    print("\n[2/6] 检查外部测试数据...")

    test_files = sorted([

        f for f in os.listdir(DATA_DIR)

        if f.endswith("_test.csv")

    ])

    if len(test_files) != 12:

        raise RuntimeError(
            f"预期12个外部测试文件，"
            f"实际找到{len(test_files)}个。"
        )

    print("找到外部测试文件：", len(test_files))

    # --------------------------------------------------------
    # 7.3 时间顺序切分
    # --------------------------------------------------------

    print("\n[3/6] 构建训练、验证和内部测试集...")

    # 使用完整特征对应的原始目标和时间划分
    train_count = train_end - WINDOW_SIZE

    val_count = val_end - train_end

    print("训练窗口数：", train_count)

    print("验证窗口数：", val_count)

    print(
        "内部测试窗口数：",
        n - val_end
    )

    # --------------------------------------------------------
    # 7.4 保存全部评价结果
    # --------------------------------------------------------

    all_metrics = []

    training_records = []

    external_records = []

    # --------------------------------------------------------
    # 7.5 依次进行四组特征消融实验
    # --------------------------------------------------------

    print("\n[4/6] 开始四组 Ridge 特征消融实验...")

    for group_name, input_cols in FEATURE_GROUPS.items():

        print("\n" + "=" * 75)

        print("当前实验组：", group_name)

        print("输入变量数量：", len(input_cols))

        print("统计特征维度：", len(input_cols) * 5)

        print("=" * 75)

        # 读取当前组输入特征
        X_raw, y_raw = load_data(
            IDENTIFICATION_FILE,
            input_cols
        )

        # 构建统计特征
        X_features, y_targets, persistence_values = (
            build_dataset(X_raw, y_raw)
        )

        # 时间顺序划分
        X_train = X_features[:train_count]

        y_train = y_targets[:train_count]

        X_val = X_features[
            train_count:train_count + val_count
        ]

        y_val = y_targets[
            train_count:train_count + val_count
        ]

        X_internal = X_features[
            train_count + val_count:
        ]

        y_internal = y_targets[
            train_count + val_count:
        ]

        persistence_internal = persistence_values[
            train_count + val_count:
        ]

        # ----------------------------------------------------
        # 标准化
        # ----------------------------------------------------

        x_scaler = StandardScaler()

        y_scaler = StandardScaler()

        X_train_scaled = x_scaler.fit_transform(
            X_train
        )

        y_train_scaled = y_scaler.fit_transform(
            y_train
        )

        X_val_scaled = x_scaler.transform(
            X_val
        )

        X_internal_scaled = x_scaler.transform(
            X_internal
        )

        # ----------------------------------------------------
        # 创建 Ridge
        # ----------------------------------------------------

        model = Ridge(
            alpha=RIDGE_ALPHA
        )

        model.fit(
            X_train_scaled,
            y_train_scaled
        )

        # ----------------------------------------------------
        # 验证集评价
        # ----------------------------------------------------

        val_pred_scaled = model.predict(
            X_val_scaled
        )

        val_pred = y_scaler.inverse_transform(
            val_pred_scaled
        )

        val_macro = calculate_metrics(
            y_val,
            val_pred
        )[-1]

        print("\n验证集结果：")

        print(
            f"MAE  = {val_macro['MAE']:.8f}"
        )

        print(
            f"RMSE = {val_macro['RMSE']:.8f}"
        )

        print(
            f"R2   = {val_macro['R2']:.8f}"
        )

        # ----------------------------------------------------
        # 内部测试集评价
        # ----------------------------------------------------

        internal_pred_scaled = model.predict(
            X_internal_scaled
        )

        internal_pred = y_scaler.inverse_transform(
            internal_pred_scaled
        )

        evaluate_dataset(
            group_name,
            "identification_internal_test",
            y_internal,
            internal_pred,
            all_metrics
        )

        # Persistence内部测试
        if group_name == "A_pressure_only":

            evaluate_dataset(
                "Persistence",
                "identification_internal_test",
                y_internal,
                persistence_internal,
                all_metrics
            )

        # ----------------------------------------------------
        # 保存模型和标准化器
        # ----------------------------------------------------

        group_model_dir = os.path.join(
            MODEL_DIR,
            group_name
        )

        os.makedirs(
            group_model_dir,
            exist_ok=True
        )

        joblib.dump(
            model,
            os.path.join(
                group_model_dir,
                "ridge_model.joblib"
            )
        )

        joblib.dump(
            x_scaler,
            os.path.join(
                group_model_dir,
                "x_scaler.joblib"
            )
        )

        joblib.dump(
            y_scaler,
            os.path.join(
                group_model_dir,
                "y_scaler.joblib"
            )
        )

        training_records.append({

            "model": group_name,

            "input_variables": len(input_cols),

            "statistical_features": len(input_cols) * 5,

            "training_samples": len(X_train),

            "validation_MAE": val_macro["MAE"],

            "validation_RMSE": val_macro["RMSE"],

            "validation_R2": val_macro["R2"]

        })

        # ----------------------------------------------------
        # 外部测试工况
        # ----------------------------------------------------

        print("\n开始评价12个外部测试工况...")

        for filename in test_files:

            file_path = os.path.join(
                DATA_DIR,
                filename
            )

            X_test_raw, y_test_raw = load_data(
                file_path,
                input_cols
            )

            X_test_features, y_test, persistence_test = (
                build_dataset(
                    X_test_raw,
                    y_test_raw
                )
            )

            X_test_scaled = x_scaler.transform(
                X_test_features
            )

            dataset_name = filename.replace(
                ".csv",
                ""
            )

            # 每组只记录一次Persistence
            if group_name == "A_pressure_only":

                evaluate_dataset(
                    "Persistence",
                    dataset_name,
                    y_test,
                    persistence_test,
                    all_metrics
                )

            # Ridge预测
            pred_scaled = model.predict(
                X_test_scaled
            )

            pred = y_scaler.inverse_transform(
                pred_scaled
            )

            evaluate_dataset(
                group_name,
                dataset_name,
                y_test,
                pred,
                all_metrics
            )

            macro = calculate_metrics(
                y_test,
                pred
            )[-1]

            print(
                f"{dataset_name:48s}"
                f" MAE={macro['MAE']:.8f}"
                f" RMSE={macro['RMSE']:.8f}"
                f" R2={macro['R2']:.8f}"
            )

        print(
            "\n当前实验组完成：",
            group_name
        )

    # --------------------------------------------------------
    # 7.6 保存评价结果
    # --------------------------------------------------------

    print("\n[5/6] 保存实验结果...")

    metrics_df = pd.DataFrame(
        all_metrics
    )

    # 每关节指标
    by_joint_path = os.path.join(
        TABLE_DIR,
        "ridge_ablation_metrics_by_joint.csv"
    )

    metrics_df.to_csv(
        by_joint_path,
        index=False,
        encoding="utf-8-sig"
    )

    # 宏平均指标
    macro_df = metrics_df[
        metrics_df["joint"] == "MACRO_AVERAGE"
    ].copy()

    summary_path = os.path.join(
        TABLE_DIR,
        "ridge_ablation_metrics_summary.csv"
    )

    macro_df.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    # 训练和验证结果
    training_df = pd.DataFrame(
        training_records
    )

    training_path = os.path.join(
        TABLE_DIR,
        "ridge_ablation_training_summary.csv"
    )

    training_df.to_csv(
        training_path,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 7.7 计算12个外部测试工况平均结果
    # --------------------------------------------------------

    print("\n[6/6] 计算外部测试平均结果...")

    external_df = macro_df[
        macro_df["dataset"]
        != "identification_internal_test"
    ]

    external_summary = (

        external_df

        .groupby("model")[["MAE", "RMSE", "R2"]]

        .mean()

        .sort_values("MAE")

    )

    external_path = os.path.join(
        TABLE_DIR,
        "ridge_ablation_external_average.csv"
    )

    external_summary.to_csv(
        external_path,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 输出结果
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print("Ridge 特征消融实验完成！")

    print("=" * 75)

    print("\n12个外部测试工况平均结果：")

    print(
        external_summary.to_string()
    )

    print("\n结果文件：")

    print(by_joint_path)

    print(summary_path)

    print(training_path)

    print(external_path)

    print("\n模型保存目录：")

    print(MODEL_DIR)


if __name__ == "__main__":

    main()