from openpi.training.config import TrainConfig, DataConfig
from openpi.models import pi0_config
from pathlib import Path

# 定义一个名为 "my_real_data_config" 的配置
class MyRealDataConfig(DataConfig):
    # 修改这里：指向您生成的 LeRobot 数据集位置
    # 注意：如果 convert 脚本使用了 --local-dir，那么这里的 repo_id 应该是不带 local/ 前缀的目录名吗？
    # 实际上，如果 OpenPI 的 DataConfig 支持直接指定本地路径更好。
    # 让我们看看 DataConfig 的定义。
    pass

def get_config():
    return TrainConfig(
        name="my_real_data_config",
        # 这里必须配置正确的数据参数
        data=DataConfig(
            # OpenPI 目前似乎重度依赖 LeRobotDataset 从 Hugging Face Hub 或 LeRobot 默认缓存加载
            # 如果我们把数据放在了 /data/zijianzhang/lerobot_dataset_output/local/put_green_square
            # 那么我们需要欺骗 LeRobot 让它以为这就是它的数据。
            # 或者我们简单地配置 repo_id="local/put_green_square"
            # 并设置环境变量 LEROBOT_HOME="/data/zijianzhang/lerobot_dataset_output"
            repo_id="local/put_green_square", 
        ),
        model=pi0_config.Pi0Config(),
        batch_size=8,
        num_train_steps=1000,
    )
