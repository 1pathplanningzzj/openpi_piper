import pickle
import numpy as np

# 全局参数：时间戳长度阈值，超过此值的数据片段将被过滤掉
MAX_TIMESTEP_LENGTH = 90

def denoise_qvel(qvel_data):
    """
    对qvel数据进行去噪处理
    
    Args:
        qvel_data: list of arrays, each array is the velocity of all joints at one timestep
        
    Returns:
        denoised_qvel: 去噪后的qvel数据
    """
    denoised_qvel = [arr.copy() for arr in qvel_data]  # 深拷贝避免修改原数据
    
    num_timesteps = len(qvel_data)
    num_joints = len(qvel_data[0]) if num_timesteps > 0 else 0
    
    SMOOTH_THRES = 0.2
    SPIKE_THRES = 0.3

    # 对每个关节进行去噪
    for joint_idx in range(num_joints):
        # 处理t=0的边界情况：只判断t=0和t=1
        if num_timesteps > 1:
            vel_0 = abs(qvel_data[0][joint_idx])
            vel_1 = abs(qvel_data[1][joint_idx])
            
            # 如果时刻0和时刻1的速度都小于SMOOTH_THRES，则将时刻0设为0
            if vel_0 < SMOOTH_THRES and vel_1 < SMOOTH_THRES:
                denoised_qvel[0][joint_idx] = 0.0
        
        # 处理中间时刻：合并两个去噪条件
        for t in range(1, num_timesteps - 1):
            prev_vel = abs(qvel_data[t-1][joint_idx])
            current_vel = abs(qvel_data[t][joint_idx])
            next_vel = abs(qvel_data[t+1][joint_idx])
            
            # 条件1：如果t-1到t+1三个时刻的速度都小于SMOOTH_THRES
            condition1 = prev_vel < SMOOTH_THRES and current_vel < SMOOTH_THRES and next_vel < SMOOTH_THRES
            
            # 条件2：如果t-1和t+1都为0，且t时刻速度小于SPIKE_THRES
            condition2 = prev_vel < 1e-3 and next_vel < 1e-3 and current_vel < SPIKE_THRES
            
            # 如果满足任一条件，则认为当前时刻的速度为0
            if condition1 or condition2:
                denoised_qvel[t][joint_idx] = 0.0
    
    return denoised_qvel

def find_action_start_index(qvel_data):
    """
    找到第一个有动作的时刻索引
    
    Args:
        qvel_data: list of arrays, denoised qvel data
        
    Returns:
        start_idx: 第一个有动作的时刻索引，如果没有找到则返回0
    """
    num_timesteps = len(qvel_data)
    
    for t in range(num_timesteps):
        # 检查当前时刻所有关节速度是否都不为0
        if any(abs(qvel_data[t][joint]) > 1e-6 for joint in range(len(qvel_data[0]))):
            return t
    
    # 如果所有时刻都没有动作，返回0
    return 0

def find_action_end_index(qvel_data):
    """
    找到最后一个有动作的时刻索引
    
    Args:
        qvel_data: list of arrays, denoised qvel data
        
    Returns:
        end_idx: 最后一个有动作的时刻索引，如果没有找到则返回len(qvel_data)-1
    """
    num_timesteps = len(qvel_data)
    
    # 从后向前遍历
    for t in range(num_timesteps - 1, -1, -1):
        # 检查当前时刻所有关节速度是否都不为0
        if any(abs(qvel_data[t][joint]) > 1e-6 for joint in range(len(qvel_data[0]))):
            return t
    
    # 如果所有时刻都没有动作，返回最后一个索引
    return num_timesteps - 1

def remove_deadzone(pkl_path, output_path):
    """
    移除pkl文件开头和结尾的无动作区间
    
    Args:
        pkl_path: 输入pkl文件路径
        output_path: 输出pkl文件路径
        
    Returns:
        new_data: 处理后的数据，如果被过滤掉则返回None
    """
    assert output_path is not None

    # 读取数据
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    # 检查时间戳长度过滤条件
    qvel_data = data['/observations/qvel']
    original_length = len(qvel_data)
    
    print(f"原始数据长度: {original_length} 帧")
    print(f"原始数据字段: {list(data.keys())}")
    
    # 进行去噪处理
    denoised_qvel = denoise_qvel(qvel_data)
    
    print(f"qvel数据形状: {len(denoised_qvel)} 帧 x {len(denoised_qvel[0])} 关节")
    
    # 找到第一个和最后一个有动作的时刻
    start_idx = find_action_start_index(denoised_qvel)
    end_idx = find_action_end_index(denoised_qvel)
    
    print(f"第一个有动作的时刻: 第 {start_idx} 帧")
    print(f"最后一个有动作的时刻: 第 {end_idx} 帧")
    
    # 如果开头和结尾都有动作，无需删除
    if start_idx == 0 and end_idx == original_length - 1:
        print("数据开头和结尾都有动作，无需删除")
        new_data = data
    else:
        # 删除无动作区间
        new_data = {}
        for key, value in data.items():
            if key == 'instructions':
                # instructions字段不是时序排列
                new_data[key] = value
            else:
                # 对于列表类型的数据（时间序列），删除开头和结尾部分
                assert isinstance(value, list)
                new_data[key] = value[start_idx:end_idx+1]
        
        print(f"删除后数据长度: {len(new_data['/observations/qvel'])} 帧")
        print(f"删除了开头 {start_idx} 帧无动作数据")
        print(f"删除了结尾 {original_length - end_idx - 1} 帧无动作数据")
    
    # 在删除dead zone后检查数据长度是否超过阈值
    processed_length = len(new_data['/observations/qvel'])
    print(f"处理后数据长度: {processed_length} 帧")
    
    # 如果处理后的数据长度超过阈值，跳过此文件
    if processed_length > MAX_TIMESTEP_LENGTH:
        print(f"⏭️ 处理后数据长度 ({processed_length}) 超过阈值 ({MAX_TIMESTEP_LENGTH})，跳过此文件")
        return None
    
    print(f"数据长度检查通过: {processed_length} <= {MAX_TIMESTEP_LENGTH}")
    
    # 保存结果
    if output_path is None:
        output_path = pkl_path
    
    with open(output_path, 'wb') as f:
        assert len(new_data['instructions']) > 0
        pickle.dump(new_data, f)
    
    print(f"结果已保存到: {output_path}")

    return new_data

import os
import argparse

def process_folder(input_folder, output_folder):
    """
    处理整个数据文件夹，摊平目录结构
    
    Args:
        input_folder: 输入文件夹路径（如aloha_arm_only）
        output_folder: 输出文件夹路径（如aloha_arm_only_trimmed）
    """
    # 创建输出文件夹
    os.makedirs(output_folder, exist_ok=True)
    
    # 获取所有pkl文件
    pkl_files = []
    for root, dirs, files in os.walk(input_folder):
        for file in files:
            if file.endswith('.pkl'):
                pkl_files.append(os.path.join(root, file))
    
    print(f"找到 {len(pkl_files)} 个pkl文件需要处理")
    print(f"时间戳长度阈值: {MAX_TIMESTEP_LENGTH} 帧")
    print(f"将过滤掉长度超过 {MAX_TIMESTEP_LENGTH} 帧的数据片段")
    
    # 处理每个pkl文件
    processed_count = 0
    filtered_count = 0
    error_count = 0
    
    for i, pkl_path in enumerate(pkl_files):
        print(f"\n{'='*60}")
        print(f"处理进度: {i+1}/{len(pkl_files)}")
        print(f"文件路径: {pkl_path}")
        print(f"{'='*60}")
        
        # 获取原始文件名
        filename = os.path.basename(pkl_path)
        
        # 确定输出文件路径 - 摊平目录结构
        # 如果文件名重复，可以添加前缀来区分
        output_path = os.path.join(output_folder, filename)
        
        # 如果输出文件已存在，添加时间戳或序号来避免覆盖
        counter = 1
        original_output_path = output_path
        while os.path.exists(output_path):
            name, ext = os.path.splitext(original_output_path)
            output_path = f"{name}_{counter}{ext}"
            counter += 1
        
        try:
            # 处理文件
            result = remove_deadzone(pkl_path, output_path)
            
            if result is None:
                # 文件被过滤掉了
                filtered_count += 1
                print(f"⏭️ 文件被过滤（长度超过阈值），未保存")
            else:
                processed_count += 1
                print(f"✅ 文件处理成功，保存到: {output_path}")
            
        except Exception as e:
            error_count += 1
            print(f"❌ 文件处理失败: {e}")
    
    print(f"\n{'='*60}")
    print(f"批量处理完成!")
    print(f"总文件数: {len(pkl_files)}")
    print(f"成功处理: {processed_count}")
    print(f"被过滤: {filtered_count} (长度 > {MAX_TIMESTEP_LENGTH})")
    print(f"处理错误: {error_count}")
    print(f"输出目录: {output_folder}")
    print(f"{'='*60}")

def main():
    """主函数 - 使用命令行参数"""
    parser = argparse.ArgumentParser(description='批量处理pkl文件，去除开头和结尾无动作区间')
    parser.add_argument('--input', type=str, default='/root/autodl-tmp/aloha_arm_only_1126/up')
    parser.add_argument('--output', type=str, default='/root/autodl-tmp/aloha_arm_only_1126_trimmed/up')
    
    args = parser.parse_args()
    input_folder = args.input
    output_folder = args.output
    
    # 验证输入文件夹是否存在
    if not os.path.exists(input_folder):
        print(f"❌ 输入文件夹不存在: {input_folder}")
        return
    
    # 显示设置
    print("=" * 50)
    print("批量pkl文件去死区处理工具（开头和结尾）")
    print("=" * 50)
    print(f"📁 输入文件夹: {input_folder}")
    print(f"📁 输出文件夹: {output_folder}")
    print(f"📁 输出结构: 摊平目录（不再区分down_instructed/up_instructed）")
    print("=" * 50)
    
    # 开始批量处理
    process_folder(input_folder, output_folder)

if __name__ == "__main__":
    main()

    # # test:
    # pkl_root = '/root/autodl-tmp/aloha_arm_only/down_instructed'
    # pkl_path = pkl_root + '/episode_63.pkl'
    # remove_deadzone(pkl_path, './test.pkl')