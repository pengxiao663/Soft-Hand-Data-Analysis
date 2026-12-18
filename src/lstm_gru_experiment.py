import os
import glob
import copy
import random
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import joblib


warnings.filterwarnings("ignore")


# ============================================================
# 一、基础配置
# ============================================================

PROJECT_DIR = "/home/px/soft_robot_data_mining"

DATA_DIR = os.path.join(
    PROJECT_DIR, "data", "processed", "extracted"
)

RESULT_DIR = os.path.join(PROJECT_DIR, "results")

MODEL_DIR = os.path.join(RESULT_DIR, "models")
TABLE_DIR = os.path.join(RESULT_DIR, "tables")
FIGURE_DIR = os.path.join(RESULT_DIR, "figures")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)


IDENTIFICATION_FILE = os.path.join(
    DATA_DIR,
    "orientation_0deg_payload_0g_identification.csv"
)


# 随机种子
RANDOM_STATE = 42

# 时间窗口
WINDOW_SIZES = [25, 50, 100]

# 网络参数
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.1

# 训练参数
BATCH_SIZE = 256
MAX_EPOCHS = 60
LEARNING_RATE = 0.001
PATIENCE = 12

# CPU线程数
CPU_THREADS = 4


# ============================================================
# 二、设置随机种子和计算设备
# ============================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(RANDOM_STATE)

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

torch.set_num_threads(CPU_THREADS)

print("=" * 70)
print("计算设备：", DEVICE)
print("PyTorch版本：", torch.__version__)
print("=" * 70)


# ============================================================
# 三、输入和输出特征
# ============================================================

pressure_channels = [
    "p11", "p12",
    "p21", "p22",
    "p31", "p32",
    "p41", "p42",
    "p51", "p52"
]

# 10路实际压力 + 10路期望压力
PRESSURE_COLUMNS = (
    [name + "_Pa" for name in pressure_channels]
    +
    [name + "_d_Pa" for name in pressure_channels]
)

JOINT_COLUMNS = [
    "q1_rad",
    "q2_rad",
    "q3_rad",
    "q4_rad",
    "q5_rad"
]

VELOCITY_COLUMNS = [
    "qd1_rads",
    "qd2_rads",
    "qd3_rads",
    "qd4_rads",
    "qd5_rads"
]

# 一共30个输入特征
FEATURE_COLUMNS = (
    PRESSURE_COLUMNS
    +
    JOINT_COLUMNS
    +
    VELOCITY_COLUMNS
)

# 五个预测目标
TARGET_COLUMNS = JOINT_COLUMNS

NUM_FEATURES = len(FEATURE_COLUMNS)
NUM_TARGETS = len(TARGET_COLUMNS)

assert NUM_FEATURES == 30
assert NUM_TARGETS == 5


# ============================================================
# 四、读取CSV数据
# ============================================================

def load_dataset(file_path):

    df = pd.read_csv(file_path)

    required_columns = (
        FEATURE_COLUMNS
        +
        TARGET_COLUMNS
    )

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"数据缺少字段：{missing}\n文件：{file_path}"
        )

    X = df[FEATURE_COLUMNS].to_numpy(
        dtype=np.float32
    )

    y = df[TARGET_COLUMNS].to_numpy(
        dtype=np.float32
    )

    if not np.isfinite(X).all():
        raise ValueError(
            f"输入数据存在缺失值或无穷值：{file_path}"
        )

    if not np.isfinite(y).all():
        raise ValueError(
            f"输出数据存在缺失值或无穷值：{file_path}"
        )

    return X, y


# ============================================================
# 五、按需生成时间窗口
# ============================================================

class TimeSeriesDataset(Dataset):

    def __init__(
        self,
        X,
        y,
        q_scaled,
        start,
        end,
        window_size
    ):

        self.X = X
        self.y = y
        self.q_scaled = q_scaled

        self.start = start
        self.end = end

        self.window_size = window_size

        # 预测目标索引从 start + window_size 开始
        self.first_target = start + window_size

        self.length = end - self.first_target

        if self.length <= 0:
            raise ValueError(
                "数据长度不足以生成当前时间窗口"
            )

    def __len__(self):

        return self.length

    def __getitem__(self, index):

        target_idx = self.first_target + index

        # 历史窗口
        x_window = self.X[
            target_idx - self.window_size:target_idx
        ]

        # 未来一个时刻的关节角度
        y_target = self.y[target_idx]

        # 当前时刻关节角度，用于Persistence基线
        q_current = self.q_scaled[target_idx - 1]

        return (
            torch.from_numpy(x_window),
            torch.from_numpy(y_target),
            torch.from_numpy(q_current)
        )


# ============================================================
# 六、建立LSTM和GRU模型
# ============================================================

class RecurrentModel(nn.Module):

    def __init__(
        self,
        model_type,
        input_size=30,
        hidden_size=64,
        num_layers=2,
        output_size=5,
        dropout=0.1
    ):

        super().__init__()

        self.model_type = model_type

        if model_type == "LSTM":

            self.rnn = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout
            )

        elif model_type == "GRU":

            self.rnn = nn.GRU(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout
            )

        else:

            raise ValueError(
                "模型类型必须为LSTM或GRU"
            )

        self.fc = nn.Sequential(

            nn.Linear(hidden_size, 64),

            nn.ReLU(),

            nn.Linear(64, output_size)

        )

    def forward(self, x):

        output, _ = self.rnn(x)

        # 取最后一个时间步的隐藏状态
        last_output = output[:, -1, :]

        prediction = self.fc(last_output)

        return prediction


# ============================================================
# 七、创建DataLoader
# ============================================================

def create_loader(dataset, shuffle):

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=False
    )


# ============================================================
# 八、训练模型
# ============================================================

def train_model(
    model,
    train_loader,
    val_loader,
    model_name
):

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_loss = float("inf")

    best_state = None

    patience_count = 0

    history = []

    for epoch in range(MAX_EPOCHS):

        # ----------------------------------------------------
        # 训练阶段
        # ----------------------------------------------------

        model.train()

        train_loss_sum = 0.0

        train_count = 0

        for X_batch, y_batch, _ in train_loader:

            X_batch = X_batch.to(DEVICE)

            y_batch = y_batch.to(DEVICE)

            optimizer.zero_grad()

            predictions = model(X_batch)

            loss = criterion(
                predictions,
                y_batch
            )

            loss.backward()

            optimizer.step()

            batch_size = len(X_batch)

            train_loss_sum += loss.item() * batch_size

            train_count += batch_size

        train_loss = train_loss_sum / train_count

        # ----------------------------------------------------
        # 验证阶段
        # ----------------------------------------------------

        model.eval()

        val_loss_sum = 0.0

        val_count = 0

        with torch.no_grad():

            for X_batch, y_batch, _ in val_loader:

                X_batch = X_batch.to(DEVICE)

                y_batch = y_batch.to(DEVICE)

                predictions = model(X_batch)

                loss = criterion(
                    predictions,
                    y_batch
                )

                batch_size = len(X_batch)

                val_loss_sum += loss.item() * batch_size

                val_count += batch_size

        val_loss = val_loss_sum / val_count

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss
        })

        print(
            f"{model_name} | "
            f"Epoch {epoch + 1:03d}/{MAX_EPOCHS} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f}"
        )

        # ----------------------------------------------------
        # 保存最佳模型
        # ----------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience_count = 0

        else:

            patience_count += 1

        # 早停
        if patience_count >= PATIENCE:

            print("触发Early Stopping，提前停止训练。")

            break

    # 恢复最佳模型
    if best_state is not None:

        model.load_state_dict(best_state)

    return model, history, best_val_loss


# ============================================================
# 九、模型预测
# ============================================================

def predict_model(model, loader):

    model.eval()

    predictions = []

    true_values = []

    persistence_values = []

    with torch.no_grad():

        for X_batch, y_batch, q_current in loader:

            X_batch = X_batch.to(DEVICE)

            pred = model(X_batch)

            predictions.append(
                pred.cpu().numpy()
            )

            true_values.append(
                y_batch.numpy()
            )

            persistence_values.append(
                q_current.numpy()
            )

    predictions = np.concatenate(predictions, axis=0)

    true_values = np.concatenate(true_values, axis=0)

    persistence_values = np.concatenate(
        persistence_values,
        axis=0
    )

    return predictions, true_values, persistence_values


# ============================================================
# 十、计算评价指标
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    model_name,
    dataset_name,
    split_name
):

    rows = []

    # 每个关节单独计算
    for i, joint in enumerate(TARGET_COLUMNS):

        mae = mean_absolute_error(
            y_true[:, i],
            y_pred[:, i]
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_true[:, i],
                y_pred[:, i]
            )
        )

        r2 = r2_score(
            y_true[:, i],
            y_pred[:, i]
        )

        rows.append({

            "model": model_name,

            "dataset": dataset_name,

            "split": split_name,

            "joint": joint,

            "MAE": mae,

            "RMSE": rmse,

            "R2": r2

        })

    # 五个关节总体指标
    mae_all = mean_absolute_error(
        y_true,
        y_pred
    )

    rmse_all = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred
        )
    )

    r2_all = r2_score(
        y_true,
        y_pred,
        multioutput="uniform_average"
    )

    rows.append({

        "model": model_name,

        "dataset": dataset_name,

        "split": split_name,

        "joint": "Average",

        "MAE": mae_all,

        "RMSE": rmse_all,

        "R2": r2_all

    })

    return rows


# ============================================================
# 十一、保存预测结果
# ============================================================

def save_predictions(
    y_true,
    y_pred,
    persistence_pred,
    model_name,
    dataset_name,
    window_size
):

    result = {}

    for i, joint in enumerate(TARGET_COLUMNS):

        result[f"{joint}_true"] = y_true[:, i]

        result[f"{joint}_pred"] = y_pred[:, i]

        result[f"{joint}_persistence"] = (
            persistence_pred[:, i]
        )

    result_df = pd.DataFrame(result)

    safe_name = dataset_name.replace(".csv", "")

    output_path = os.path.join(
        TABLE_DIR,
        f"{model_name}_window{window_size}_{safe_name}_predictions.csv"
    )

    result_df.to_csv(
        output_path,
        index=False
    )


# ============================================================
# 十二、主程序
# ============================================================

def main():

    print("\n" + "=" * 70)

    print("LSTM / GRU 气动软体机器人动态预测实验")

    print("=" * 70)

    # --------------------------------------------------------
    # 1. 读取Identification数据
    # --------------------------------------------------------

    print("\n[1] 读取Identification数据")

    X_raw, y_raw = load_dataset(
        IDENTIFICATION_FILE
    )

    n_samples = len(X_raw)

    print("样本数量：", n_samples)

    print("输入特征数量：", X_raw.shape[1])

    print("输出特征数量：", y_raw.shape[1])

    # --------------------------------------------------------
    # 2. 按时间顺序划分
    # --------------------------------------------------------

    train_end = int(n_samples * 0.70)

    val_end = int(n_samples * 0.85)

    print("\n[2] 时间顺序划分")

    print("训练区间：", 0, train_end)

    print("验证区间：", train_end, val_end)

    print("内部测试区间：", val_end, n_samples)

    # --------------------------------------------------------
    # 3. 标准化
    # --------------------------------------------------------

    print("\n[3] 数据标准化")

    x_scaler = StandardScaler()

    y_scaler = StandardScaler()

    # 只能使用训练区间拟合
    x_scaler.fit(
        X_raw[:train_end]
    )

    y_scaler.fit(
        y_raw[:train_end]
    )

    # 转换全部数据
    X_scaled = x_scaler.transform(
        X_raw
    ).astype(np.float32)

    y_scaled = y_scaler.transform(
        y_raw
    ).astype(np.float32)

    # 当前关节角度也使用目标标准化器转换
    q_scaled = y_scaled

    print("标准化完成。")

    # --------------------------------------------------------
    # 4. 创建外部测试文件列表
    # --------------------------------------------------------

    test_files = sorted(
        glob.glob(
            os.path.join(DATA_DIR, "*_test.csv")
        )
    )

    if len(test_files) != 12:

        raise ValueError(
            f"预期有12个Test文件，实际找到{len(test_files)}个。"
        )

    print("\n[4] 找到独立测试文件：", len(test_files))

    # --------------------------------------------------------
    # 5. 结果容器
    # --------------------------------------------------------

    all_metrics = []

    all_history = []

    # --------------------------------------------------------
    # 6. 循环不同时间窗口
    # --------------------------------------------------------

    for window_size in WINDOW_SIZES:

        print("\n" + "#" * 70)

        print(
            f"当前历史窗口：{window_size} "
            f"({window_size / 50:.2f}秒)"
        )

        print("#" * 70)

        # 创建训练集
        train_dataset = TimeSeriesDataset(
            X_scaled,
            y_scaled,
            q_scaled,
            start=0,
            end=train_end,
            window_size=window_size
        )

        # 创建验证集
        val_dataset = TimeSeriesDataset(
            X_scaled,
            y_scaled,
            q_scaled,
            start=train_end,
            end=val_end,
            window_size=window_size
        )

        # 创建内部测试集
        internal_dataset = TimeSeriesDataset(
            X_scaled,
            y_scaled,
            q_scaled,
            start=val_end,
            end=n_samples,
            window_size=window_size
        )

        train_loader = create_loader(
            train_dataset,
            shuffle=True
        )

        val_loader = create_loader(
            val_dataset,
            shuffle=False
        )

        internal_loader = create_loader(
            internal_dataset,
            shuffle=False
        )

        print("训练窗口数：", len(train_dataset))

        print("验证窗口数：", len(val_dataset))

        print("内部测试窗口数：", len(internal_dataset))

        # ----------------------------------------------------
        # 7. 依次训练LSTM和GRU
        # ----------------------------------------------------

        for model_type in ["LSTM", "GRU"]:

            model_name = model_type

            experiment_name = (
                f"{model_type}_window{window_size}"
            )

            print("\n" + "=" * 70)

            print("开始实验：", experiment_name)

            print("=" * 70)

            model = RecurrentModel(
                model_type=model_type,
                input_size=NUM_FEATURES,
                hidden_size=HIDDEN_SIZE,
                num_layers=NUM_LAYERS,
                output_size=NUM_TARGETS,
                dropout=DROPOUT
            ).to(DEVICE)

            # 训练
            model, history, best_val_loss = train_model(
                model,
                train_loader,
                val_loader,
                experiment_name
            )

            # 保存训练历史
            for item in history:

                all_history.append({

                    "model": model_type,

                    "window_size": window_size,

                    **item

                })

            # 保存模型参数
            model_path = os.path.join(
                MODEL_DIR,
                f"{experiment_name}.pt"
            )

            torch.save(
                {
                    "model_type": model_type,
                    "window_size": window_size,
                    "input_size": NUM_FEATURES,
                    "hidden_size": HIDDEN_SIZE,
                    "num_layers": NUM_LAYERS,
                    "output_size": NUM_TARGETS,
                    "dropout": DROPOUT,
                    "model_state_dict": model.state_dict(),
                    "best_val_loss": best_val_loss
                },
                model_path
            )

            # 保存标准化器
            scaler_path = os.path.join(
                MODEL_DIR,
                f"{experiment_name}_scalers.joblib"
            )

            joblib.dump(
                {
                    "x_scaler": x_scaler,
                    "y_scaler": y_scaler,
                    "feature_columns": FEATURE_COLUMNS,
                    "target_columns": TARGET_COLUMNS
                },
                scaler_path
            )

            print("模型已保存：", model_path)

            # ------------------------------------------------
            # 8. 内部测试集评价
            # ------------------------------------------------

            pred_scaled, true_scaled, persistence_scaled = (
                predict_model(
                    model,
                    internal_loader
                )
            )

            pred = y_scaler.inverse_transform(
                pred_scaled
            )

            true = y_scaler.inverse_transform(
                true_scaled
            )

            persistence = y_scaler.inverse_transform(
                persistence_scaled
            )

            rows = calculate_metrics(
                true,
                pred,
                experiment_name,
                "identification",
                "internal_test"
            )

            all_metrics.extend(rows)

            # Persistence基线
            rows = calculate_metrics(
                true,
                persistence,
                "Persistence",
                "identification",
                "internal_test"
            )

            all_metrics.extend(rows)

            # ------------------------------------------------
            # 9. 验证集评价
            # ------------------------------------------------

            pred_scaled, true_scaled, persistence_scaled = (
                predict_model(
                    model,
                    val_loader
                )
            )

            pred = y_scaler.inverse_transform(
                pred_scaled
            )

            true = y_scaler.inverse_transform(
                true_scaled
            )

            persistence = y_scaler.inverse_transform(
                persistence_scaled
            )

            rows = calculate_metrics(
                true,
                pred,
                experiment_name,
                "identification",
                "validation"
            )

            all_metrics.extend(rows)

            rows = calculate_metrics(
                true,
                persistence,
                "Persistence",
                "identification",
                "validation"
            )

            all_metrics.extend(rows)

            # ------------------------------------------------
            # 10. 外部测试
            # ------------------------------------------------

            for test_file in test_files:

                dataset_name = os.path.basename(
                    test_file
                )

                print(
                    f"\n{experiment_name} 测试："
                    f"{dataset_name}"
                )

                X_test_raw, y_test_raw = load_dataset(
                    test_file
                )

                X_test_scaled = x_scaler.transform(
                    X_test_raw
                ).astype(np.float32)

                y_test_scaled = y_scaler.transform(
                    y_test_raw
                ).astype(np.float32)

                q_test_scaled = y_test_scaled

                external_dataset = TimeSeriesDataset(
                    X_test_scaled,
                    y_test_scaled,
                    q_test_scaled,
                    start=0,
                    end=len(X_test_scaled),
                    window_size=window_size
                )

                external_loader = create_loader(
                    external_dataset,
                    shuffle=False
                )

                pred_scaled, true_scaled, persistence_scaled = (
                    predict_model(
                        model,
                        external_loader
                    )
                )

                pred = y_scaler.inverse_transform(
                    pred_scaled
                )

                true = y_scaler.inverse_transform(
                    true_scaled
                )

                persistence = y_scaler.inverse_transform(
                    persistence_scaled
                )

                # 神经网络评价
                rows = calculate_metrics(
                    true,
                    pred,
                    experiment_name,
                    dataset_name,
                    "external_test"
                )

                all_metrics.extend(rows)

                # Persistence评价
                rows = calculate_metrics(
                    true,
                    persistence,
                    "Persistence",
                    dataset_name,
                    "external_test"
                )

                all_metrics.extend(rows)

                # 保存0°、0g预测数据
                if dataset_name == (
                    "orientation_0deg_payload_0g_test.csv"
                ):

                    save_predictions(
                        true,
                        pred,
                        persistence,
                        model_type,
                        dataset_name.replace(".csv", ""),
                        window_size
                    )

            print(
                f"\n{experiment_name} 实验完成！"
            )

    # --------------------------------------------------------
    # 11. 保存全部指标
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("所有动态预测实验完成，正在保存结果")

    print("=" * 70)

    metrics_df = pd.DataFrame(
        all_metrics
    )

    metrics_path = os.path.join(
        TABLE_DIR,
        "lstm_gru_metrics_by_joint.csv"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False
    )

    # 总体指标
    summary_df = metrics_df[
        metrics_df["joint"] == "Average"
    ].copy()

    summary_path = os.path.join(
        TABLE_DIR,
        "lstm_gru_metrics_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    # 训练历史
    history_df = pd.DataFrame(
        all_history
    )

    history_path = os.path.join(
        TABLE_DIR,
        "lstm_gru_training_history.csv"
    )

    history_df.to_csv(
        history_path,
        index=False
    )

    # --------------------------------------------------------
    # 12. 输出同工况测试结果
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("0°、0g 同工况动态预测结果")

    print("=" * 70)

    baseline_result = summary_df[
        (summary_df["split"] == "external_test")
        &
        (
            summary_df["dataset"]
            ==
            "orientation_0deg_payload_0g_test.csv"
        )
    ]

    print(
        baseline_result[
            [
                "model",
                "MAE",
                "RMSE",
                "R2"
            ]
        ].to_string(index=False)
    )

    # --------------------------------------------------------
    # 13. 输出跨工况结果
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("跨工况动态预测结果")

    print("=" * 70)

    cross_result = summary_df[
        (summary_df["split"] == "external_test")
        &
        (
            summary_df["dataset"]
            !=
            "orientation_0deg_payload_0g_test.csv"
        )
    ]

    print(
        cross_result[
            [
                "model",
                "dataset",
                "MAE",
                "RMSE",
                "R2"
            ]
        ].to_string(index=False)
    )

    print("\n结果保存位置：")

    print(metrics_path)

    print(summary_path)

    print(history_path)

    print("\n动态预测实验全部完成！")


if __name__ == "__main__":

    main()