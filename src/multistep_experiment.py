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

MODEL_DIR = os.path.join(
    RESULT_DIR, "models", "multistep"
)

TABLE_DIR = os.path.join(
    RESULT_DIR, "tables"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)


IDENTIFICATION_FILE = os.path.join(
    DATA_DIR,
    "orientation_0deg_payload_0g_identification.csv"
)


# ============================================================
# 二、实验参数
# ============================================================

RANDOM_STATE = 42

# 真实采样频率
SAMPLING_FREQUENCY = 50.0

DT = 1.0 / SAMPLING_FREQUENCY

# 历史窗口长度：25个点
WINDOW_SIZE = 25

# 直接预测未来1、5、10、25步
HORIZONS = [1, 5, 10, 25]

# 网络参数
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.1

# 训练参数
BATCH_SIZE = 256
MAX_EPOCHS = 60
LEARNING_RATE = 0.001
PATIENCE = 12

CPU_THREADS = 4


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


# 五个关节角度
JOINT_COLUMNS = [
    "q1_rad",
    "q2_rad",
    "q3_rad",
    "q4_rad",
    "q5_rad"
]


# 五个关节角速度
VELOCITY_COLUMNS = [
    "qd1_rads",
    "qd2_rads",
    "qd3_rads",
    "qd4_rads",
    "qd5_rads"
]


# 30个输入特征
FEATURE_COLUMNS = (
    PRESSURE_COLUMNS
    +
    JOINT_COLUMNS
    +
    VELOCITY_COLUMNS
)


# 5个输出目标
TARGET_COLUMNS = JOINT_COLUMNS


NUM_FEATURES = len(FEATURE_COLUMNS)
NUM_TARGETS = len(TARGET_COLUMNS)


assert NUM_FEATURES == 30
assert NUM_TARGETS == 5


# ============================================================
# 四、随机种子和计算设备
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
# 五、读取CSV数据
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
# 六、直接多步预测数据集
# ============================================================

class DirectMultiStepDataset(Dataset):

    def __init__(
        self,
        X,
        y,
        split_start,
        split_end,
        window_size,
        horizon
    ):

        self.X = X

        self.y = y

        self.window_size = window_size

        self.horizon = horizon

        # 预测目标必须位于当前数据区间
        #
        # 输入窗口最后一个点：
        # target_idx - horizon
        #
        # 输入窗口第一个点：
        # target_idx - horizon - window_size + 1

        first_valid_target = (
            window_size - 1 + horizon
        )

        self.target_indices = np.arange(
            max(split_start, first_valid_target),
            split_end,
            dtype=np.int64
        )

        if len(self.target_indices) == 0:

            raise ValueError(
                "当前区间无法生成预测样本。"
            )

    def __len__(self):

        return len(self.target_indices)

    def __getitem__(self, index):

        target_idx = int(
            self.target_indices[index]
        )

        # 预测起点
        anchor_idx = (
            target_idx - self.horizon
        )

        # 历史窗口
        window_start = (
            anchor_idx - self.window_size + 1
        )

        window_end = anchor_idx + 1

        x_window = self.X[
            window_start:window_end
        ]

        # 未来目标
        y_target = self.y[target_idx]

        # Persistence基线：
        # 使用预测起点时刻的关节角度
        q_current = self.y[anchor_idx]

        return (
            torch.from_numpy(x_window),
            torch.from_numpy(y_target),
            torch.from_numpy(q_current)
        )


# ============================================================
# 七、创建DataLoader
# ============================================================

def create_loader(dataset, shuffle):

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        drop_last=False
    )


# ============================================================
# 八、LSTM / GRU模型
# ============================================================

class RecurrentModel(nn.Module):

    def __init__(
        self,
        model_type,
        input_size,
        hidden_size,
        num_layers,
        output_size,
        dropout
    ):

        super().__init__()

        self.model_type = model_type

        recurrent_dropout = (
            dropout if num_layers > 1 else 0.0
        )

        if model_type == "LSTM":

            self.rnn = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=recurrent_dropout
            )

        elif model_type == "GRU":

            self.rnn = nn.GRU(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=recurrent_dropout
            )

        else:

            raise ValueError(
                "模型类型必须为LSTM或GRU"
            )

        self.fc = nn.Sequential(

            nn.Linear(
                hidden_size,
                hidden_size
            ),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(
                hidden_size,
                output_size
            )
        )

    def forward(self, x):

        output, _ = self.rnn(x)

        last_output = output[:, -1, :]

        return self.fc(last_output)


# ============================================================
# 九、模型训练
# ============================================================

def train_model(
    model,
    train_loader,
    val_loader,
    experiment_name
):

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_loss = float("inf")

    best_state = None

    patience_counter = 0

    history = []

    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):

        # -------------------------------
        # 训练阶段
        # -------------------------------

        model.train()

        train_losses = []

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

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            train_losses.append(
                loss.item()
            )

        train_loss = np.mean(
            train_losses
        )

        # -------------------------------
        # 验证阶段
        # -------------------------------

        model.eval()

        val_losses = []

        with torch.no_grad():

            for X_batch, y_batch, _ in val_loader:

                X_batch = X_batch.to(DEVICE)

                y_batch = y_batch.to(DEVICE)

                predictions = model(X_batch)

                loss = criterion(
                    predictions,
                    y_batch
                )

                val_losses.append(
                    loss.item()
                )

        val_loss = np.mean(
            val_losses
        )

        history.append({

            "epoch": epoch,

            "train_loss": train_loss,

            "val_loss": val_loss

        })

        print(
            f"{experiment_name} | "
            f"Epoch {epoch:03d}/{MAX_EPOCHS} | "
            f"Train={train_loss:.8f} | "
            f"Val={val_loss:.8f}"
        )

        # -------------------------------
        # Early Stopping
        # -------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print(
                "触发Early Stopping，"
                f"最佳验证损失={best_val_loss:.8f}"
            )

            break

    if best_state is not None:

        model.load_state_dict(
            best_state
        )

    return (
        model,
        history,
        best_val_loss
    )


# ============================================================
# 十、模型预测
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

    predictions = np.concatenate(
        predictions,
        axis=0
    )

    true_values = np.concatenate(
        true_values,
        axis=0
    )

    persistence_values = np.concatenate(
        persistence_values,
        axis=0
    )

    return (
        predictions,
        true_values,
        persistence_values
    )


# ============================================================
# 十一、计算评价指标
# ============================================================

def calculate_metrics(
    y_true,
    y_pred
):

    rows = []

    for i, joint_name in enumerate(
        TARGET_COLUMNS
    ):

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

            "joint": joint_name,

            "MAE": mae,

            "RMSE": rmse,

            "R2": r2

        })

    mean_mae = np.mean([
        row["MAE"] for row in rows
    ])

    mean_rmse = np.mean([
        row["RMSE"] for row in rows
    ])

    mean_r2 = np.mean([
        row["R2"] for row in rows
    ])

    average = {

        "MAE": mean_mae,

        "RMSE": mean_rmse,

        "R2": mean_r2

    }

    return rows, average


# ============================================================
# 十二、评价模型和Persistence
# ============================================================

def evaluate_model(
    model,
    loader,
    y_scaler,
    model_name,
    dataset_name,
    horizon,
    all_metrics,
    save_predictions=False
):

    (
        pred_scaled,
        true_scaled,
        persistence_scaled
    ) = predict_model(
        model,
        loader
    )

    # 反标准化
    pred = y_scaler.inverse_transform(
        pred_scaled
    )

    true = y_scaler.inverse_transform(
        true_scaled
    )

    persistence = y_scaler.inverse_transform(
        persistence_scaled
    )

    # -------------------------------
    # 神经网络模型
    # -------------------------------

    model_rows, model_avg = calculate_metrics(
        true,
        pred
    )

    for row in model_rows:

        all_metrics.append({

            "model": model_name,

            "dataset": dataset_name,

            "horizon": horizon,

            "horizon_seconds": horizon * DT,

            **row

        })

    all_metrics.append({

        "model": model_name,

        "dataset": dataset_name,

        "horizon": horizon,

        "horizon_seconds": horizon * DT,

        "joint": "MACRO_AVERAGE",

        **model_avg

    })

    # -------------------------------
    # Persistence
    # -------------------------------

    persistence_rows, persistence_avg = calculate_metrics(
        true,
        persistence
    )

    for row in persistence_rows:

        all_metrics.append({

            "model": "Persistence",

            "dataset": dataset_name,

            "horizon": horizon,

            "horizon_seconds": horizon * DT,

            **row

        })

    all_metrics.append({

        "model": "Persistence",

        "dataset": dataset_name,

        "horizon": horizon,

        "horizon_seconds": horizon * DT,

        "joint": "MACRO_AVERAGE",

        **persistence_avg

    })

    # -------------------------------
    # 输出结果
    # -------------------------------

    print("\n数据集：", dataset_name)

    print("模型：", model_name)

    print(
        f"预测时间：{horizon * DT:.2f}秒"
    )

    print(
        "模型 MAE:",
        round(model_avg["MAE"], 6)
    )

    print(
        "Persistence MAE:",
        round(persistence_avg["MAE"], 6)
    )

    print(
        "模型 RMSE:",
        round(model_avg["RMSE"], 6)
    )

    print(
        "Persistence RMSE:",
        round(persistence_avg["RMSE"], 6)
    )

    print(
        "模型 R2:",
        round(model_avg["R2"], 6)
    )

    print(
        "Persistence R2:",
        round(persistence_avg["R2"], 6)
    )

    # -------------------------------
    # 保存预测结果
    # -------------------------------

    if save_predictions:

        output = {}

        for i, joint_name in enumerate(
            TARGET_COLUMNS
        ):

            output[
                f"{joint_name}_true"
            ] = true[:, i]

            output[
                f"{joint_name}_pred"
            ] = pred[:, i]

            output[
                f"{joint_name}_persistence"
            ] = persistence[:, i]

        output_df = pd.DataFrame(
            output
        )

        output_path = os.path.join(
            TABLE_DIR,
            f"multistep_predictions_{model_name}_h{horizon}.csv"
        )

        output_df.to_csv(
            output_path,
            index=False
        )


# ============================================================
# 十三、主程序
# ============================================================

def main():

    print("\n" + "=" * 70)

    print(
        "LSTM / GRU 气动软体机器人直接多步预测实验"
    )

    print("=" * 70)

    print("设备：", DEVICE)

    print("采样频率：", SAMPLING_FREQUENCY)

    print("采样间隔：", DT)

    print("历史窗口：", WINDOW_SIZE)

    print("预测步长：", HORIZONS)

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
    # 2. 时间顺序划分
    # --------------------------------------------------------

    train_end = int(
        n_samples * 0.70
    )

    val_end = int(
        n_samples * 0.85
    )

    print("\n[2] 时间顺序划分")

    print(
        "训练区间：",
        0,
        train_end
    )

    print(
        "验证区间：",
        train_end,
        val_end
    )

    print(
        "内部测试区间：",
        val_end,
        n_samples
    )

    # --------------------------------------------------------
    # 3. 标准化
    # --------------------------------------------------------

    print("\n[3] 数据标准化")

    x_scaler = StandardScaler()

    y_scaler = StandardScaler()

    # 只能使用训练集拟合
    x_scaler.fit(
        X_raw[:train_end]
    )

    y_scaler.fit(
        y_raw[:train_end]
    )

    X_scaled = x_scaler.transform(
        X_raw
    ).astype(np.float32)

    y_scaled = y_scaler.transform(
        y_raw
    ).astype(np.float32)

    print("标准化完成。")

    # --------------------------------------------------------
    # 4. 获取12个外部测试文件
    # --------------------------------------------------------

    test_files = sorted(
        glob.glob(
            os.path.join(
                DATA_DIR,
                "*_test.csv"
            )
        )
    )

    if len(test_files) != 12:

        raise ValueError(
            f"预期有12个Test文件，"
            f"实际找到{len(test_files)}个。"
        )

    print("\n[4] 外部测试文件数量：", len(test_files))

    # --------------------------------------------------------
    # 5. 结果容器
    # --------------------------------------------------------

    all_metrics = []

    all_history = []

    # --------------------------------------------------------
    # 6. 循环预测步长
    # --------------------------------------------------------

    for horizon in HORIZONS:

        print("\n" + "#" * 70)

        print(
            f"预测未来{horizon}步，"
            f"对应{horizon * DT:.2f}秒"
        )

        print("#" * 70)

        # -------------------------------
        # 创建训练集
        # -------------------------------

        train_dataset = DirectMultiStepDataset(
            X_scaled,
            y_scaled,
            split_start=0,
            split_end=train_end,
            window_size=WINDOW_SIZE,
            horizon=horizon
        )

        # -------------------------------
        # 创建验证集
        # -------------------------------

        val_dataset = DirectMultiStepDataset(
            X_scaled,
            y_scaled,
            split_start=train_end,
            split_end=val_end,
            window_size=WINDOW_SIZE,
            horizon=horizon
        )

        # -------------------------------
        # 创建内部测试集
        # -------------------------------

        internal_dataset = DirectMultiStepDataset(
            X_scaled,
            y_scaled,
            split_start=val_end,
            split_end=n_samples,
            window_size=WINDOW_SIZE,
            horizon=horizon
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

        print(
            "训练样本：",
            len(train_dataset)
        )

        print(
            "验证样本：",
            len(val_dataset)
        )

        print(
            "内部测试样本：",
            len(internal_dataset)
        )

        # ----------------------------------------------------
        # 7. 训练LSTM和GRU
        # ----------------------------------------------------

        for model_type in [
            "LSTM",
            "GRU"
        ]:

            experiment_name = (
                f"{model_type}_window{WINDOW_SIZE}_h{horizon}"
            )

            print("\n" + "=" * 70)

            print(
                "开始实验：",
                experiment_name
            )

            print("=" * 70)

            # 每组实验使用固定随机种子
            set_seed(
                RANDOM_STATE
                + horizon
                + (
                    0 if model_type == "LSTM"
                    else 100
                )
            )

            model = RecurrentModel(
                model_type=model_type,
                input_size=NUM_FEATURES,
                hidden_size=HIDDEN_SIZE,
                num_layers=NUM_LAYERS,
                output_size=NUM_TARGETS,
                dropout=DROPOUT
            ).to(DEVICE)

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

                    "window_size": WINDOW_SIZE,

                    "horizon": horizon,

                    "horizon_seconds": horizon * DT,

                    **item

                })

            # 保存模型
            model_path = os.path.join(
                MODEL_DIR,
                f"{experiment_name}.pt"
            )

            torch.save(
                {
                    "model_type": model_type,
                    "window_size": WINDOW_SIZE,
                    "horizon": horizon,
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

            print(
                "模型保存：",
                model_path
            )

            # ------------------------------------------------
            # 8. 内部测试集评价
            # ------------------------------------------------

            evaluate_model(
                model=model,
                loader=internal_loader,
                y_scaler=y_scaler,
                model_name=model_type,
                dataset_name="identification_internal_test",
                horizon=horizon,
                all_metrics=all_metrics
            )

            # ------------------------------------------------
            # 9. 外部测试集评价
            # ------------------------------------------------

            for test_file in test_files:

                dataset_name = os.path.basename(
                    test_file
                ).replace(
                    ".csv",
                    ""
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

                external_dataset = DirectMultiStepDataset(
                    X_test_scaled,
                    y_test_scaled,
                    split_start=0,
                    split_end=len(X_test_scaled),
                    window_size=WINDOW_SIZE,
                    horizon=horizon
                )

                external_loader = create_loader(
                    external_dataset,
                    shuffle=False
                )

                # 仅保存0度、0g工况的预测序列
                save_predictions = (
                    dataset_name
                    == "orientation_0deg_payload_0g_test"
                )

                evaluate_model(
                    model=model,
                    loader=external_loader,
                    y_scaler=y_scaler,
                    model_name=model_type,
                    dataset_name=dataset_name,
                    horizon=horizon,
                    all_metrics=all_metrics,
                    save_predictions=save_predictions
                )

        # ----------------------------------------------------
        # 10. 保存当前累计结果
        # ----------------------------------------------------

        metrics_df = pd.DataFrame(
            all_metrics
        )

        metrics_df.to_csv(
            os.path.join(
                TABLE_DIR,
                "multistep_metrics_by_joint.csv"
            ),
            index=False
        )

        history_df = pd.DataFrame(
            all_history
        )

        history_df.to_csv(
            os.path.join(
                TABLE_DIR,
                "multistep_training_history.csv"
            ),
            index=False
        )

    # --------------------------------------------------------
    # 11. 最终汇总
    # --------------------------------------------------------

    metrics_df = pd.DataFrame(
        all_metrics
    )

    metrics_df.to_csv(
        os.path.join(
            TABLE_DIR,
            "multistep_metrics_by_joint.csv"
        ),
        index=False
    )

    # 提取五个关节的宏平均结果
    summary_df = metrics_df[
        metrics_df["joint"] == "MACRO_AVERAGE"
    ].copy()

    summary_df.to_csv(
        os.path.join(
            TABLE_DIR,
            "multistep_metrics_summary.csv"
        ),
        index=False
    )

    history_df = pd.DataFrame(
        all_history
    )

    history_df.to_csv(
        os.path.join(
            TABLE_DIR,
            "multistep_training_history.csv"
        ),
        index=False
    )

    print("\n" + "=" * 70)

    print("全部多步预测实验完成！")

    print("=" * 70)

    print("\n多步预测汇总结果：")

    print(
        summary_df[
            [
                "model",
                "dataset",
                "horizon",
                "horizon_seconds",
                "MAE",
                "RMSE",
                "R2"
            ]
        ].to_string(index=False)
    )

    print("\n结果文件：")

    print(
        os.path.join(
            TABLE_DIR,
            "multistep_metrics_by_joint.csv"
        )
    )

    print(
        os.path.join(
            TABLE_DIR,
            "multistep_metrics_summary.csv"
        )
    )

    print(
        os.path.join(
            TABLE_DIR,
            "multistep_training_history.csv"
        )
    )

    print("\n模型保存目录：")

    print(MODEL_DIR)


# ============================================================
# 十四、程序入口
# ============================================================

if __name__ == "__main__":

    main()
