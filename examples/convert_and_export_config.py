import dataclasses
import json
import pathlib
from typing import Any, Dict

from openpi.training import config


def dataclass_to_dict(obj: Any) -> Dict[str, Any]:
    """递归地将数据类对象转换为字典，处理嵌套的数据类和特殊类型。"""
    if dataclasses.is_dataclass(obj):
        result = {}
        for field_name, field_value in dataclasses.asdict(obj).items():
            # 跳过以 _ 开头的私有字段
            if field_name.startswith('_'):
                continue
            result[field_name] = dataclass_to_dict(field_value)
        return result
    elif isinstance(obj, dict):
        # 过滤掉以 _ 开头的键
        return {k: dataclass_to_dict(v) for k, v in obj.items() if not k.startswith('_')}
    elif isinstance(obj, (list, tuple)):
        return [dataclass_to_dict(item) for item in obj]
    elif hasattr(obj, '__dict__'):
        # 处理非数据类对象
        return dataclass_to_dict(obj.__dict__)
    elif isinstance(obj, pathlib.Path):
        return str(obj)
    else:
        # 处理基本类型和无法序列化的对象
        try:
            json.dumps(obj)  # 测试是否可以序列化
            return obj
        except (TypeError, ValueError):
            return str(obj)


def convert_config_to_json(config_name: str, output_path: str = None) -> None:
    """将指定名称的配置转换为 JSON 并保存到文件。"""
    # 获取配置对象
    cfg = config.get_config(config_name)
    
    # 转换为可序列化的字典
    cfg_dict = dataclass_to_dict(cfg)
    
    # 确定输出路径
    if output_path is None:
        output_path = f"{config_name}_config.json"
    
    # 保存为 JSON
    with open(output_path, "w") as f:
        json.dump(cfg_dict, f, indent=2, ensure_ascii=False)
    
    print(f"配置已保存到: {output_path}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="将配置转换为 JSON 格式")
    parser.add_argument("config_name", type=str, help="配置名称")
    parser.add_argument("--output", "-o", type=str, help="输出文件路径")
    
    args = parser.parse_args()
    
    convert_config_to_json(args.config_name, args.output)