import os
import glob
import pandas as pd
import numpy as np

# =====================================================
# 1. 路径配置
# =====================================================

BASE_DIR = "/home/px/soft_robot_data_mining"

DATA_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "extracted"
)

RESULT_DIR = os.path.join(
    BASE_DIR,
    "results",
    "tables"
)

os.makedirs(RESULT_DIR, exist_ok=True)


# =====================================================
# 2. 查找 CSV 文件
# =====================================================

csv_files = sorted(
    glob.glob(os.path.join(DATA_DIR, "*.csv"))
)

if not csv_files:
    raise FileNotFoundError("没有找到 CSV 文件！")

print("=" * 80)
print("SPONGE 数据集审查")
print("=" * 80)

print(f"数据文件数量：{len(csv_files)}")


# =====================================================
# 3. 创建统计结果
# =====================================================

summary = []

report_path = os.path.join(
    RESULT_DIR,
    "data_audit_report.txt"
)

with open(report_path, "w", encoding="utf-8") as report:

    report.write("SPONGE 五关节气动软体机器人数据集审查报告\n")
    report.write("=" * 80 + "\n\n")

    # =================================================
    # 4. 逐个读取 CSV
    # =================================================

    for csv_path in csv_files:

        filename = os.path.basename(csv_path)

        print("\n" + "=" * 80)
        print("文件：", filename)

        try:
            df = pd.read_csv(csv_path)

            # -----------------------------------------
            # 基本信息
            # -----------------------------------------

            rows, cols = df.shape

            print("数据规模：", df.shape)

            print("字段：", df.columns.tolist())

            print("缺失值数量：", df.isnull().sum().sum())

            print("重复行数量：", df.duplicated().sum())

            # -----------------------------------------
            # 保存统计结果
            # -----------------------------------------

            summary.append({
                "filename": filename,
                "rows": rows,
                "columns": cols,
                "missing_values": int(df.isnull().sum().sum()),
                "duplicate_rows": int(df.duplicated().sum()),
                "memory_MB": round(
                    df.memory_usage(deep=True).sum() / 1024**2,
                    3
                )
            })

            # -----------------------------------------
            # 写入报告
            # -----------------------------------------

            report.write("\n" + "=" * 80 + "\n")

            report.write(f"文件名称：{filename}\n")

            report.write(f"数据规模：{df.shape}\n")

            report.write("\n字段名称：\n")

            report.write(str(df.columns.tolist()) + "\n")

            report.write("\n数据类型：\n")

            report.write(str(df.dtypes) + "\n")

            report.write("\n缺失值统计：\n")

            report.write(str(df.isnull().sum()) + "\n")

            report.write("\n重复行数量：\n")

            report.write(str(df.duplicated().sum()) + "\n")

            report.write("\n前五行数据：\n")

            report.write(df.head().to_string() + "\n")

            report.write("\n数值变量统计：\n")

            report.write(
                df.describe().T.to_string() + "\n"
            )

        except Exception as e:

            print("读取失败：", repr(e))

            summary.append({
                "filename": filename,
                "rows": None,
                "columns": None,
                "missing_values": None,
                "duplicate_rows": None,
                "memory_MB": None
            })

            report.write(
                f"\n文件读取失败：{filename}\n{repr(e)}\n"
            )


# =====================================================
# 5. 保存所有文件的汇总表
# =====================================================

summary_df = pd.DataFrame(summary)

summary_path = os.path.join(
    RESULT_DIR,
    "dataset_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False,
    encoding="utf-8-sig"
)


# =====================================================
# 6. 输出最终结果
# =====================================================

print("\n" + "=" * 80)

print("数据集审查完成！")

print("=" * 80)

print(summary_df.to_string(index=False))

print("\n审查报告保存位置：")
print(report_path)

print("\n数据汇总表保存位置：")
print(summary_path)