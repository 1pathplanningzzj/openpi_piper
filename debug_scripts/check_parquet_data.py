import pandas as pd
import os

def analyze_parquet_file(file_path: str):
    """
    读取 Parquet 文件，显示列名（键值）和数据类型。

    Args:
        file_path: Parquet 文件的完整路径。
    """
    if not os.path.exists(file_path):
        print(f"错误：文件未找到在路径: {file_path}")
        return

    try:
        # 1. 使用 Pandas 读取 Parquet 文件
        # read_parquet 会将 Parquet 文件中的列加载为 Pandas DataFrame
        df = pd.read_parquet(file_path)

        # 2. 显示文件的键值（即 DataFrame 的列名）
        print("=" * 30)
        print(f"✅ 文件: {os.path.basename(file_path)} 的键值 (列名):")
        print("=" * 30)
        for column in df.columns:
            print(f"- {column}")
        
        # 3. 显示文件的数据类型
        # .dtypes 返回每一列的数据类型
        print("\n" + "=" * 30)
        print("✅ 文件的数据类型 (Pandas dtypes):")
        print("=" * 30)
        print(df.dtypes)
        
        # 4. 示例：显示前几行数据
        print("\n" + "=" * 30)
        print("✅ 文件前 5 行数据 (示例):")
        print("=" * 30)
        print(df.head())

    except Exception as e:
        print(f"读取文件时发生错误: {e}")

# 请将此处的文件路径替换为您的实际文件路径
FILE_PATH = "/home/shanzhao/.cache/huggingface/lerobot/tsinghua_vlna/up-down-0924/data/chunk-000/episode_000000.parquet"

analyze_parquet_file(FILE_PATH)