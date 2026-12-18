# -*- coding: utf-8 -*-

"""
传统机器学习模型对比实验
项目：气动软体机器人关节运动预测

输入：
    过去25个采样点（0.5秒）的30维传感器及运动特征

输出：
    当前预测时刻的5个关节角度

训练：
    0°、0g identification 数据
    按时间顺序70%训练、15%验证、15%内部测试

测试：
    identification内部测试集
    12个外部测试工况

模型：
    Ridge
    Random Forest
    Extra Trees
    HistGradientBoosting
    SVR
    MLP
    Persistence
"""

import os
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor
)
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")


# ============================================================
# 1. 路径与实验参数
# ============================================================

PROJECT_DIR = "/home/px/soft_robot_data_mining"

DATA_DIR = os.path.join(
    PROJECT_DIR, "data", "processed", "extracted"
)

RESULT_DIR = os.path.join(PROJECT_DIR, "results")

MODEL_DIR = os.path.join(
    RESULT_DIR, "models", "traditional_ml"
)

TABLE_DIR = os.path.join(RESULT_DIR, "tables")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)


IDENTIFICATION_FILE = os.path.join(
    DATA_DIR,
    "orientation_0deg_payload_0g_identification.csv"
)

WINDOW_SIZE = 25
RANDOM_STATE = 42

# SVR使用部分训练样本，避免RBF核计算量过大
SVR_MAX_SAMPLES = 8000


# ============================================================
# 2. 定义输入和输出特征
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

JOINT_ANGLE_COLS = [
    "q1_rad", "q2_rad", "q3_rad",
    "q4_rad", "q5_rad"
]

JOINT_VELOCITY_COLS = [
    "qd1_rads", "qd2_rads", "qd3_rads",
    "qd4_rads", "qd5_rads"
]

INPUT_COLS = (
    ACTUAL_PRESSURE_COLS
    + DESIRED_PRESSURE_COLS
    + JOINT_ANGLE_COLS
    + JOINT_VELOCITY_COLS
)

TARGET_COLS = JOINT_ANGLE_COLS

assert len(INPUT_COLS) == 30
assert len(TARGET_COLS) == 5


# ============================================================
# 3. 读取数据
# ============================================================

def load_data(file_path):

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"找不到数据文件：{file_path}"
        )

    df = pd.read_csv(file_path)

    required_cols = INPUT_COLS + ["time_s"]

    missing = [
        col for col in required_cols
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"数据文件缺少字段：{missing}"
        )

    if df[required_cols].isnull().any().any():
        raise ValueError(
            f"数据文件存在缺失值：{file_path}"
        )

    X = df[INPUT_COLS].to_numpy(dtype=np.float32)
    y = df[TARGET_COLS].to_numpy(dtype=np.float32)

    return X, y


# ============================================================
# 4. 提取时间窗口统计特征
# ============================================================

def extract_temporal_features(X, window_size=25):

    """
    对每个预测时刻，使用之前25个采样点提取统计特征。

    每个原始输入变量提取5个特征：
        1. last：窗口最后一个值
        2. mean：窗口均值
        3. std：窗口标准差
        4. slope：窗口线性变化趋势
        5. range：窗口最大值减最小值

    30个输入变量 × 5 = 150维特征。

    返回：
        features：形状为 (N-window_size, 150)
        target_start：第一个预测目标对应的原始数据索引
    """

    from numpy.lib.stride_tricks import sliding_window_view

    if len(X) <= window_size:
        raise ValueError("数据长度不足以构建时间窗口。")

    # 每个窗口包含25个历史采样点
    # 结果形状：(窗口数, 特征数, 窗口长度)
    windows = sliding_window_view(
        X,
        window_shape=window_size,
        axis=0
    )[:-1]

    last = windows[:, :, -1]
    mean = np.mean(windows, axis=2)
    std = np.std(windows, axis=2)
    value_range = (
        np.max(windows, axis=2)
        - np.min(windows, axis=2)
    )

    # 计算窗口内线性趋势斜率
    t = np.arange(window_size, dtype=np.float32)
    t = t - np.mean(t)

    denominator = np.sum(t ** 2)

    slope = np.sum(
        windows * t.reshape(1, 1, -1),
        axis=2
    ) / denominator

    features = np.concatenate(
        [last, mean, std, slope, value_range],
        axis=1
    )

    return features.astype(np.float32)


# ============================================================
# 5. 构建时间顺序数据集
# ============================================================

def build_dataset(X, y):

    features = extract_temporal_features(
        X, WINDOW_SIZE
    )

    # 特征窗口结束时刻为 t-1
    # 预测目标为 t
    targets = y[WINDOW_SIZE:]

    # Persistence使用预测起点时刻的关节角度
    persistence = y[WINDOW_SIZE - 1:-1]

    assert len(features) == len(targets)
    assert len(targets) == len(persistence)

    return features, targets, persistence


# ============================================================
# 6. 定义评价指标
# ============================================================

def calculate_metrics(y_true, y_pred):

    mae = mean_absolute_error(
        y_true, y_pred, multioutput="raw_values"
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true, y_pred, multioutput="raw_values"
        )
    )

    r2 = r2_score(
        y_true, y_pred, multioutput="raw_values"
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


# ============================================================
# 7. 定义传统机器学习模型
# ============================================================

def create_models():

    models = {

        "Ridge": Ridge(
            alpha=1.0
        ),

        "RandomForest": RandomForestRegressor(
            n_estimators=150,
            max_depth=20,
            min_samples_leaf=2,
            max_features=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=150,
            max_depth=20,
            min_samples_leaf=2,
            max_features=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "HistGradientBoosting": MultiOutputRegressor(
            HistGradientBoostingRegressor(
                max_iter=150,
                max_leaf_nodes=31,
                learning_rate=0.08,
                l2_regularization=0.1,
                random_state=RANDOM_STATE
            )
        ),

        "SVR": MultiOutputRegressor(
            SVR(
                kernel="rbf",
                C=10,
                epsilon=0.01,
                gamma="scale"
            )
        ),

        "MLP": MLPRegressor(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=0.001,
            learning_rate_init=0.001,
            max_iter=300,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            random_state=RANDOM_STATE
        )
    }

    return models


# ============================================================
# 8. 评价一个数据集
# ============================================================

def evaluate_dataset(
    model_name,
    dataset_name,
    y_true,
    y_pred,
    result_list
):

    metrics = calculate_metrics(y_true, y_pred)

    for item in metrics:

        result_list.append({
            "model": model_name,
            "dataset": dataset_name,
            **item
        })


# ============================================================
# 9. 主实验程序
# ============================================================

def main():

    print("=" * 70)
    print("传统机器学习模型对比实验")
    print("=" * 70)

    # --------------------------------------------------------
    # 9.1 加载 identification 数据
    # --------------------------------------------------------

    print("\n[1/6] 加载 identification 数据...")

    X_raw, y_raw = load_data(
        IDENTIFICATION_FILE
    )

    n = len(X_raw)

    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    print("总样本数：", n)
    print("训练区间：", WINDOW_SIZE, "至", train_end - 1)
    print("验证目标区间：", train_end, "至", val_end - 1)
    print("内部测试目标区间：", val_end, "至", n - 1)

    # --------------------------------------------------------
    # 9.2 提取统计特征
    # --------------------------------------------------------

    print("\n[2/6] 提取时间窗口统计特征...")

    X_features, y_targets, persistence_values = (
        build_dataset(X_raw, y_raw)
    )

    # 特征矩阵第0行对应原始目标索引WINDOW_SIZE
    train_count = train_end - WINDOW_SIZE
    val_count = val_end - train_end

    X_train = X_features[:train_count]
    y_train = y_targets[:train_count]

    X_val = X_features[
        train_count:train_count + val_count
    ]

    y_val = y_targets[
        train_count:train_count + val_count
    ]

    X_internal_test = X_features[
        train_count + val_count:
    ]

    y_internal_test = y_targets[
        train_count + val_count:
    ]

    persistence_internal = persistence_values[
        train_count + val_count:
    ]

    print("训练样本：", len(X_train))
    print("验证样本：", len(X_val))
    print("内部测试样本：", len(X_internal_test))
    print("统计特征维度：", X_train.shape[1])

    # --------------------------------------------------------
    # 9.3 标准化
    # --------------------------------------------------------

    print("\n[3/6] 标准化特征...")

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    # 只能使用训练集拟合标准化器
    X_train_scaled = x_scaler.fit_transform(
        X_train
    )

    y_train_scaled = y_scaler.fit_transform(
        y_train
    )

    X_val_scaled = x_scaler.transform(X_val)

    X_internal_scaled = x_scaler.transform(
        X_internal_test
    )

    # 保存标准化器
    joblib.dump(
        x_scaler,
        os.path.join(MODEL_DIR, "x_scaler.joblib")
    )

    joblib.dump(
        y_scaler,
        os.path.join(MODEL_DIR, "y_scaler.joblib")
    )

    # --------------------------------------------------------
    # 9.4 创建模型
    # --------------------------------------------------------

    print("\n[4/6] 创建传统机器学习模型...")

    models = create_models()

    all_metrics = []
    training_records = []

    # --------------------------------------------------------
    # 9.5 训练和内部测试
    # --------------------------------------------------------

    print("\n[5/6] 训练模型并进行内部测试...")

    for model_name, model in models.items():

        print("\n" + "-" * 60)
        print("当前模型：", model_name)

        # SVR训练样本过多时进行固定随机抽样
        if model_name == "SVR" and len(X_train_scaled) > SVR_MAX_SAMPLES:

            rng = np.random.default_rng(RANDOM_STATE)

            selected = rng.choice(
                len(X_train_scaled),
                size=SVR_MAX_SAMPLES,
                replace=False
            )

            X_fit = X_train_scaled[selected]
            y_fit = y_train_scaled[selected]

            print(
                f"SVR使用训练样本：{len(X_fit)}"
                f" / {len(X_train_scaled)}"
            )

        else:

            X_fit = X_train_scaled
            y_fit = y_train_scaled

        model.fit(X_fit, y_fit)

        # 验证集评价
        val_pred_scaled = model.predict(
            X_val_scaled
        )

        val_pred = y_scaler.inverse_transform(
            val_pred_scaled
        )

        val_metrics = calculate_metrics(
            y_val, val_pred
        )

        val_macro = val_metrics[-1]

        print(
            "验证集 MAE:",
            round(val_macro["MAE"], 6),
            "RMSE:",
            round(val_macro["RMSE"], 6),
            "R2:",
            round(val_macro["R2"], 6)
        )

        # 内部测试
        internal_pred_scaled = model.predict(
            X_internal_scaled
        )

        internal_pred = y_scaler.inverse_transform(
            internal_pred_scaled
        )

        evaluate_dataset(
            model_name,
            "identification_internal_test",
            y_internal_test,
            internal_pred,
            all_metrics
        )

        # 保存模型
        model_path = os.path.join(
            MODEL_DIR,
            f"{model_name}.joblib"
        )

        joblib.dump(model, model_path)

        training_records.append({
            "model": model_name,
            "training_samples": len(X_fit),
            "validation_MAE": val_macro["MAE"],
            "validation_RMSE": val_macro["RMSE"],
            "validation_R2": val_macro["R2"]
        })

        print("模型已保存：", model_path)

    # --------------------------------------------------------
    # 9.6 Persistence内部测试
    # --------------------------------------------------------

    evaluate_dataset(
        "Persistence",
        "identification_internal_test",
        y_internal_test,
        persistence_internal,
        all_metrics
    )

    # --------------------------------------------------------
    # 9.7 评价12个外部测试工况
    # --------------------------------------------------------

    print("\n[6/6] 评价12个外部测试工况...")

    test_files = sorted([
        f for f in os.listdir(DATA_DIR)
        if f.endswith("_test.csv")
    ])

    if len(test_files) != 12:
        raise RuntimeError(
            f"预期有12个外部测试文件，实际找到{len(test_files)}个。"
        )

    # 加载已经训练好的模型
    trained_models = {}

    for model_name in models:

        model_path = os.path.join(
            MODEL_DIR,
            f"{model_name}.joblib"
        )

        trained_models[model_name] = joblib.load(
            model_path
        )

    for filename in test_files:

        file_path = os.path.join(
            DATA_DIR, filename
        )

        print("\n测试工况：", filename)

        X_test_raw, y_test_raw = load_data(
            file_path
        )

        X_test_features, y_test, persistence_test = (
            build_dataset(X_test_raw, y_test_raw)
        )

        X_test_scaled = x_scaler.transform(
            X_test_features
        )

        dataset_name = filename.replace(".csv", "")

        # Persistence只评价一次
        evaluate_dataset(
            "Persistence",
            dataset_name,
            y_test,
            persistence_test,
            all_metrics
        )

        for model_name, model in trained_models.items():

            pred_scaled = model.predict(
                X_test_scaled
            )

            pred = y_scaler.inverse_transform(
                pred_scaled
            )

            evaluate_dataset(
                model_name,
                dataset_name,
                y_test,
                pred,
                all_metrics
            )

            macro = calculate_metrics(
                y_test, pred
            )[-1]

            print(
                f"{model_name:22s}"
                f" MAE={macro['MAE']:.6f}"
                f" RMSE={macro['RMSE']:.6f}"
                f" R2={macro['R2']:.6f}"
            )

    # --------------------------------------------------------
    # 9.8 保存实验结果
    # --------------------------------------------------------

    metrics_df = pd.DataFrame(all_metrics)

    metrics_path = os.path.join(
        TABLE_DIR,
        "traditional_ml_metrics_by_joint.csv"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False,
        encoding="utf-8-sig"
    )

    training_df = pd.DataFrame(
        training_records
    )

    training_path = os.path.join(
        TABLE_DIR,
        "traditional_ml_training_summary.csv"
    )

    training_df.to_csv(
        training_path,
        index=False,
        encoding="utf-8-sig"
    )

    # 提取宏平均指标
    macro_df = metrics_df[
        metrics_df["joint"] == "MACRO_AVERAGE"
    ].copy()

    summary_path = os.path.join(
        TABLE_DIR,
        "traditional_ml_metrics_summary.csv"
    )

    macro_df.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 9.9 输出外部工况平均表现
    # --------------------------------------------------------

    external_df = macro_df[
        macro_df["dataset"] != "identification_internal_test"
    ]

    external_summary = (
        external_df
        .groupby("model")[["MAE", "RMSE", "R2"]]
        .mean()
        .sort_values("MAE")
    )

    print("\n" + "=" * 70)
    print("12个外部测试工况的平均结果")
    print("=" * 70)

    print(external_summary.to_string())

    external_summary_path = os.path.join(
        TABLE_DIR,
        "traditional_ml_external_average.csv"
    )

    external_summary.to_csv(
        external_summary_path,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 70)
    print("传统机器学习实验完成！")
    print("=" * 70)

    print("\n结果文件：")
    print(metrics_path)
    print(summary_path)
    print(training_path)
    print(external_summary_path)

    print("\n模型保存目录：")
    print(MODEL_DIR)


if __name__ == "__main__":
    main()
