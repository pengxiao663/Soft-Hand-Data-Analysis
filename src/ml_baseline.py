import os
import glob
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.multioutput import MultiOutputRegressor

from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor


warnings.filterwarnings("ignore")


# ============================================================
# 一、项目路径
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
    "models"
)

TABLE_DIR = os.path.join(
    RESULT_DIR,
    "tables"
)

FIGURE_DIR = os.path.join(
    RESULT_DIR,
    "figures"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)


# ============================================================
# 二、实验参数
# ============================================================

IDENTIFICATION_FILE = os.path.join(
    DATA_DIR,
    "orientation_0deg_payload_0g_identification.csv"
)

# SVR使用的最大训练样本数
SVR_MAX_SAMPLES = 3000

RANDOM_STATE = 42


# ============================================================
# 三、输入特征和输出特征
# ============================================================

# 10路压力通道
pressure_channels = [
    "p11", "p12",
    "p21", "p22",
    "p31", "p32",
    "p41", "p42",
    "p51", "p52"
]

# 20个输入特征
FEATURE_COLUMNS = (
    [name + "_Pa" for name in pressure_channels]
    +
    [name + "_d_Pa" for name in pressure_channels]
)

# 5个预测目标
TARGET_COLUMNS = [
    "q1_rad",
    "q2_rad",
    "q3_rad",
    "q4_rad",
    "q5_rad"
]


# ============================================================
# 四、读取数据
# ============================================================

def load_dataset(file_path):

    df = pd.read_csv(file_path)

    required_columns = FEATURE_COLUMNS + TARGET_COLUMNS

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"文件缺少字段：{missing_columns}\n"
            f"文件：{file_path}"
        )

    # 提取输入和输出
    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)

    y = df[TARGET_COLUMNS].to_numpy(dtype=np.float64)

    # 检查无穷值和缺失值
    if not np.isfinite(X).all():
        raise ValueError(f"输入特征存在缺失值或无穷值：{file_path}")

    if not np.isfinite(y).all():
        raise ValueError(f"预测目标存在缺失值或无穷值：{file_path}")

    return X, y


# ============================================================
# 五、构建四种机器学习模型
# ============================================================

def build_models():

    models = {}

    # --------------------------------------------------------
    # 1. SVR
    # --------------------------------------------------------

    svr_pipeline = Pipeline([
        ("scaler", StandardScaler()),

        (
            "model",
            MultiOutputRegressor(
                SVR(
                    kernel="rbf",
                    C=10,
                    epsilon=0.01,
                    gamma="scale"
                ),
                n_jobs=1
            )
        )
    ])

    models["SVR"] = TransformedTargetRegressor(
        regressor=svr_pipeline,
        transformer=StandardScaler()
    )

    # --------------------------------------------------------
    # 2. Random Forest
    # --------------------------------------------------------

    rf_model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=1.0,
        n_jobs=-1,
        random_state=RANDOM_STATE
    )

    models["RandomForest"] = TransformedTargetRegressor(
        regressor=rf_model,
        transformer=StandardScaler()
    )

    # --------------------------------------------------------
    # 3. XGBoost
    # --------------------------------------------------------

    xgb_model = MultiOutputRegressor(
        XGBRegressor(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            eval_metric="rmse",
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE
        ),
        n_jobs=1
    )

    models["XGBoost"] = TransformedTargetRegressor(
        regressor=xgb_model,
        transformer=StandardScaler()
    )

    # --------------------------------------------------------
    # 4. MLP
    # --------------------------------------------------------

    mlp_pipeline = Pipeline([
        ("scaler", StandardScaler()),

        (
            "model",
            MLPRegressor(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                solver="adam",
                learning_rate_init=0.001,
                max_iter=300,
                random_state=RANDOM_STATE
            )
        )
    ])

    models["MLP"] = TransformedTargetRegressor(
        regressor=mlp_pipeline,
        transformer=StandardScaler()
    )

    return models


# ============================================================
# 六、SVR训练样本均匀抽取
# ============================================================

def sample_for_svr(X, y, max_samples=3000):

    n_samples = len(X)

    if n_samples <= max_samples:
        return X, y

    # 按照训练集时间顺序均匀抽取
    indices = np.linspace(
        0,
        n_samples - 1,
        max_samples,
        dtype=int
    )

    return X[indices], y[indices]


# ============================================================
# 七、模型评价
# ============================================================

def evaluate_model(
    model,
    X,
    y,
    model_name,
    dataset_name,
    split_name
):

    predictions = model.predict(X)

    result_rows = []

    # --------------------------------------------------------
    # 五个关节分别计算
    # --------------------------------------------------------

    for i, joint in enumerate(TARGET_COLUMNS):

        mae = mean_absolute_error(
            y[:, i],
            predictions[:, i]
        )

        rmse = np.sqrt(
            mean_squared_error(
                y[:, i],
                predictions[:, i]
            )
        )

        r2 = r2_score(
            y[:, i],
            predictions[:, i]
        )

        result_rows.append({
            "model": model_name,
            "dataset": dataset_name,
            "split": split_name,
            "joint": joint,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

    # --------------------------------------------------------
    # 五个关节的总体平均指标
    # --------------------------------------------------------

    mae_all = mean_absolute_error(
        y,
        predictions
    )

    rmse_all = np.sqrt(
        mean_squared_error(
            y,
            predictions
        )
    )

    r2_all = r2_score(
        y,
        predictions,
        multioutput="uniform_average"
    )

    result_rows.append({
        "model": model_name,
        "dataset": dataset_name,
        "split": split_name,
        "joint": "Average",
        "MAE": mae_all,
        "RMSE": rmse_all,
        "R2": r2_all
    })

    return result_rows, predictions


# ============================================================
# 八、主实验程序
# ============================================================

def main():

    print("=" * 70)
    print("气动软体机器人运动建模：机器学习基线实验")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. 读取Identification数据
    # --------------------------------------------------------

    print("\n[1] 读取Identification数据")

    X, y = load_dataset(IDENTIFICATION_FILE)

    n_samples = len(X)

    print("样本数量：", n_samples)
    print("输入特征数量：", X.shape[1])
    print("输出特征数量：", y.shape[1])

    # --------------------------------------------------------
    # 2. 按时间顺序划分数据
    # --------------------------------------------------------

    train_end = int(n_samples * 0.70)

    val_end = int(n_samples * 0.85)

    X_train = X[:train_end]
    y_train = y[:train_end]

    X_val = X[train_end:val_end]
    y_val = y[train_end:val_end]

    X_internal_test = X[val_end:]
    y_internal_test = y[val_end:]

    print("\n[2] 时间顺序数据划分")

    print("训练集：", X_train.shape)
    print("验证集：", X_val.shape)
    print("内部测试集：", X_internal_test.shape)

    # --------------------------------------------------------
    # 3. 构建模型
    # --------------------------------------------------------

    print("\n[3] 构建机器学习模型")

    models = build_models()

    all_results = []

    # --------------------------------------------------------
    # 4. 训练模型
    # --------------------------------------------------------

    for model_name, model in models.items():

        print("\n" + "=" * 70)
        print("当前模型：", model_name)
        print("=" * 70)

        # SVR单独进行均匀抽样
        if model_name == "SVR":

            X_fit, y_fit = sample_for_svr(
                X_train,
                y_train,
                SVR_MAX_SAMPLES
            )

        else:

            X_fit = X_train
            y_fit = y_train

        print("实际训练样本数：", len(X_fit))

        # 训练
        print("开始训练...")

        model.fit(X_fit, y_fit)

        print("训练完成！")

        # ----------------------------------------------------
        # 5. 验证集评价
        # ----------------------------------------------------

        print("正在评价验证集...")

        rows, _ = evaluate_model(
            model,
            X_val,
            y_val,
            model_name,
            "identification",
            "validation"
        )

        all_results.extend(rows)

        # ----------------------------------------------------
        # 6. Identification内部测试集评价
        # ----------------------------------------------------

        print("正在评价内部测试集...")

        rows, _ = evaluate_model(
            model,
            X_internal_test,
            y_internal_test,
            model_name,
            "identification",
            "internal_test"
        )

        all_results.extend(rows)

        # ----------------------------------------------------
        # 7. 保存模型
        # ----------------------------------------------------

        model_path = os.path.join(
            MODEL_DIR,
            f"{model_name}_baseline.joblib"
        )

        joblib.dump(model, model_path)

        print("模型已保存：", model_path)

        # ----------------------------------------------------
        # 8. 评价独立Test数据
        # ----------------------------------------------------

        test_files = sorted(
            glob.glob(
                os.path.join(DATA_DIR, "*_test.csv")
            )
        )

        for test_file in test_files:

            dataset_name = os.path.basename(test_file)

            print(
                f"\n正在测试：{dataset_name}"
            )

            X_test, y_test = load_dataset(test_file)

            rows, predictions = evaluate_model(
                model,
                X_test,
                y_test,
                model_name,
                dataset_name,
                "external_test"
            )

            all_results.extend(rows)

            # 保存0°、0g同工况测试的预测值
            if dataset_name == "orientation_0deg_payload_0g_test.csv":

                prediction_df = pd.DataFrame()

                for i, joint in enumerate(TARGET_COLUMNS):

                    prediction_df[f"{joint}_true"] = y_test[:, i]

                    prediction_df[f"{joint}_pred"] = predictions[:, i]

                prediction_path = os.path.join(
                    TABLE_DIR,
                    f"{model_name}_0deg_0g_predictions.csv"
                )

                prediction_df.to_csv(
                    prediction_path,
                    index=False
                )

        print(f"\n{model_name} 实验完成！")

    # --------------------------------------------------------
    # 9. 保存全部实验指标
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("所有模型实验完成，正在保存结果")
    print("=" * 70)

    result_df = pd.DataFrame(all_results)

    result_path = os.path.join(
        TABLE_DIR,
        "ml_baseline_metrics_by_joint.csv"
    )

    result_df.to_csv(
        result_path,
        index=False
    )

    print("各关节评价指标：")
    print(result_path)

    # --------------------------------------------------------
    # 10. 提取总体平均指标
    # --------------------------------------------------------

    average_df = result_df[
        result_df["joint"] == "Average"
    ].copy()

    average_path = os.path.join(
        TABLE_DIR,
        "ml_baseline_metrics_summary.csv"
    )

    average_df.to_csv(
        average_path,
        index=False
    )

    print("\n总体评价指标：")
    print(average_path)

    # --------------------------------------------------------
    # 11. 显示同工况测试结果
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("0°、0g 同工况测试结果")
    print("=" * 70)

    baseline_test = average_df[
        (average_df["split"] == "external_test")
        &
        (
            average_df["dataset"]
            ==
            "orientation_0deg_payload_0g_test.csv"
        )
    ]

    print(
        baseline_test[
            ["model", "MAE", "RMSE", "R2"]
        ].to_string(index=False)
    )

    # --------------------------------------------------------
    # 12. 显示跨工况测试结果
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("跨工况测试结果")
    print("=" * 70)

    cross_condition = average_df[
        (average_df["split"] == "external_test")
        &
        (
            average_df["dataset"]
            !=
            "orientation_0deg_payload_0g_test.csv"
        )
    ]

    print(
        cross_condition[
            ["model", "dataset", "MAE", "RMSE", "R2"]
        ].to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("机器学习基线实验全部完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()