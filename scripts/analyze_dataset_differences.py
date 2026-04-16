"""
分析LIBERA官方数据和用户采集数据的差异
比较：关节类型（delta vs absolute）、帧率、数据质量等
"""

import argparse
import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import json
from typing import Dict, List, Tuple
import glob

def load_libero_episode(hdf5_path: Path) -> Dict:
    """加载LIBERA数据的一个episode"""
    with h5py.File(hdf5_path, 'r') as f:
        # LIBERA数据格式：可能是RLDS格式或HDF5格式
        # 尝试不同的路径
        if 'data' in f:
            # 可能是libero原始格式
            demo_key = list(f['data'].keys())[0]
            demo = f[f'data/{demo_key}']
            actions = demo['actions'][:]
            states = demo['obs/joint_states'][:] if 'obs/joint_states' in demo else None
            robot_states = demo['robot_states'][:] if 'robot_states' in demo else None
        elif 'action' in f:
            # 可能是LeRobot转换后的格式
            actions = f['action'][:]
            states = f['observation/state'][:] if 'observation/state' in f else None
        else:
            # 尝试RLDS格式（通过tensorflow_datasets加载）
            raise ValueError(f"无法识别LIBERA数据格式: {hdf5_path}")
        
        return {
            'actions': actions,
            'states': states if states is not None else robot_states,
        }

def load_user_episode(hdf5_path: Path) -> Dict:
    """加载用户数据的一个episode"""
    with h5py.File(hdf5_path, 'r') as f:
        actions = f['action'][:]
        states = f['observations/qpos'][:]
        return {
            'actions': actions,
            'states': states,
        }

def compute_delta_actions(actions: np.ndarray, states: np.ndarray) -> np.ndarray:
    """计算delta actions（相对于当前状态的增量）"""
    if states is None or len(states) == 0:
        return None
    
    # 对于每个action，计算相对于前一个state的增量
    delta_actions = np.zeros_like(actions)
    for i in range(len(actions)):
        if i < len(states) - 1:
            # action[i] 应该对应 state[i+1] 的目标
            # delta = action[i] - state[i]
            delta_actions[i] = actions[i] - states[i]
        else:
            delta_actions[i] = actions[i] - states[-1]
    
    return delta_actions

def analyze_actions(actions: np.ndarray, states: np.ndarray, name: str) -> Dict:
    """分析action的统计特性"""
    stats = {
        'mean': np.mean(actions, axis=0),
        'std': np.std(actions, axis=0),
        'min': np.min(actions, axis=0),
        'max': np.max(actions, axis=0),
        'range': np.max(actions, axis=0) - np.min(actions, axis=0),
    }
    
    # 计算delta actions
    if states is not None:
        delta_actions = compute_delta_actions(actions, states)
        if delta_actions is not None:
            stats['delta_mean'] = np.mean(delta_actions, axis=0)
            stats['delta_std'] = np.std(delta_actions, axis=0)
            stats['delta_abs_mean'] = np.mean(np.abs(delta_actions), axis=0)
            stats['delta_max'] = np.max(np.abs(delta_actions), axis=0)
    
    return stats

def estimate_fps(episode_data: Dict, episode_duration_estimate: float = None) -> float:
    """估算帧率"""
    num_frames = len(episode_data['actions'])
    if episode_duration_estimate:
        fps = num_frames / episode_duration_estimate
    else:
        # 假设一个合理的episode时长（例如30秒）
        fps = num_frames / 30.0
    return fps

def plot_comparison(libero_data: Dict, user_data: Dict, output_path: Path):
    """绘制对比图"""
    fig, axes = plt.subplots(4, 2, figsize=(16, 20))
    fig.suptitle('LIBERA vs 用户数据对比分析', fontsize=16, fontweight='bold')
    
    # 1. Action轨迹对比（前6个关节）
    ax = axes[0, 0]
    for joint_idx in range(6):
        ax.plot(libero_data['actions'][:500, joint_idx], 
                label=f'LIBERA Joint {joint_idx+1}', alpha=0.7, linewidth=1)
        ax.plot(user_data['actions'][:500, joint_idx], 
                '--', label=f'用户 Joint {joint_idx+1}', alpha=0.7, linewidth=1)
    ax.set_title('Action轨迹对比（前500步，前6个关节）')
    ax.set_xlabel('Step')
    ax.set_ylabel('Action Value')
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    
    # 2. 夹爪对比
    ax = axes[0, 1]
    ax.plot(libero_data['actions'][:500, 6], label='LIBERA Gripper', linewidth=2)
    ax.plot(user_data['actions'][:500, 6], '--', label='用户 Gripper', linewidth=2)
    ax.set_title('夹爪Action对比（前500步）')
    ax.set_xlabel('Step')
    ax.set_ylabel('Gripper Action')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Action统计对比（前6个关节）
    ax = axes[1, 0]
    libero_stats = analyze_actions(libero_data['actions'], libero_data['states'], 'LIBERA')
    user_stats = analyze_actions(user_data['actions'], user_data['states'], '用户')
    
    joints = [f'J{i+1}' for i in range(6)]
    x = np.arange(len(joints))
    width = 0.35
    
    libero_std = libero_stats['std'][:6]
    user_std = user_stats['std'][:6]
    
    ax.bar(x - width/2, libero_std, width, label='LIBERA Std', alpha=0.8)
    ax.bar(x + width/2, user_std, width, label='用户 Std', alpha=0.8)
    ax.set_title('Action标准差对比（前6个关节）')
    ax.set_xlabel('Joint')
    ax.set_ylabel('Std Dev')
    ax.set_xticks(x)
    ax.set_xticklabels(joints)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # 4. 夹爪统计对比
    ax = axes[1, 1]
    libero_gripper = libero_data['actions'][:, 6]
    user_gripper = user_data['actions'][:, 6]
    
    ax.hist(libero_gripper, bins=50, alpha=0.6, label='LIBERA', density=True)
    ax.hist(user_gripper, bins=50, alpha=0.6, label='用户', density=True)
    ax.set_title('夹爪Action分布')
    ax.set_xlabel('Gripper Action Value')
    ax.set_ylabel('Density')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # 5. Delta Actions对比（如果states可用）
    if libero_data['states'] is not None and user_data['states'] is not None:
        ax = axes[2, 0]
        libero_delta = compute_delta_actions(libero_data['actions'], libero_data['states'])
        user_delta = compute_delta_actions(user_data['actions'], user_data['states'])
        
        if libero_delta is not None and user_delta is not None:
            for joint_idx in range(6):
                ax.plot(libero_delta[:500, joint_idx], 
                       label=f'LIBERA ΔJ{joint_idx+1}', alpha=0.7, linewidth=1)
                ax.plot(user_delta[:500, joint_idx], 
                       '--', label=f'用户 ΔJ{joint_idx+1}', alpha=0.7, linewidth=1)
            ax.set_title('Delta Actions对比（前500步，前6个关节）')
            ax.set_xlabel('Step')
            ax.set_ylabel('Delta Action Value')
            ax.legend(fontsize=8, ncol=2)
            ax.grid(True, alpha=0.3)
            
            # 6. Delta Actions统计
            ax = axes[2, 1]
            libero_delta_abs_mean = np.mean(np.abs(libero_delta[:, :6]), axis=0)
            user_delta_abs_mean = np.mean(np.abs(user_delta[:, :6]), axis=0)
            
            x = np.arange(len(joints))
            ax.bar(x - width/2, libero_delta_abs_mean, width, label='LIBERA |Δ|', alpha=0.8)
            ax.bar(x + width/2, user_delta_abs_mean, width, label='用户 |Δ|', alpha=0.8)
            ax.set_title('Delta Actions平均绝对值对比')
            ax.set_xlabel('Joint')
            ax.set_ylabel('Mean |Delta|')
            ax.set_xticks(x)
            ax.set_xticklabels(joints)
            ax.legend()
            ax.grid(True, alpha=0.3, axis='y')
    
    # 7. Action范围对比
    ax = axes[3, 0]
    libero_range = libero_stats['range'][:6]
    user_range = user_stats['range'][:6]
    
    x = np.arange(len(joints))
    ax.bar(x - width/2, libero_range, width, label='LIBERA Range', alpha=0.8)
    ax.bar(x + width/2, user_range, width, label='用户 Range', alpha=0.8)
    ax.set_title('Action范围对比（前6个关节）')
    ax.set_xlabel('Joint')
    ax.set_ylabel('Range (max - min)')
    ax.set_xticks(x)
    ax.set_xticklabels(joints)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # 8. 数据摘要
    ax = axes[3, 1]
    ax.axis('off')
    
    summary_text = f"""
数据摘要对比：

LIBERA数据:
  - Episode长度: {len(libero_data['actions'])} 步
  - Action形状: {libero_data['actions'].shape}
  - State形状: {libero_data['states'].shape if libero_data['states'] is not None else 'N/A'}
  - Action均值范围: [{libero_stats['mean'][:6].min():.3f}, {libero_stats['mean'][:6].max():.3f}]
  - Action标准差范围: [{libero_stats['std'][:6].min():.3f}, {libero_stats['std'][:6].max():.3f}]
  - 夹爪范围: [{libero_stats['min'][6]:.3f}, {libero_stats['max'][6]:.3f}]

用户数据:
  - Episode长度: {len(user_data['actions'])} 步
  - Action形状: {user_data['actions'].shape}
  - State形状: {user_data['states'].shape if user_data['states'] is not None else 'N/A'}
  - Action均值范围: [{user_stats['mean'][:6].min():.3f}, {user_stats['mean'][:6].max():.3f}]
  - Action标准差范围: [{user_stats['std'][:6].min():.3f}, {user_stats['std'][:6].max():.3f}]
  - 夹爪范围: [{user_stats['min'][6]:.3f}, {user_stats['max'][6]:.3f}]

关键发现:
  - LIBERA actions可能是delta（增量），用户数据是absolute（绝对位置）
  - 如果LIBERA是delta，其值应该更小（通常在[-0.1, 0.1]范围）
  - 如果用户数据是absolute，其值会更大（关节角度范围）
    """
    
    ax.text(0.1, 0.5, summary_text, fontsize=10, family='monospace',
            verticalalignment='center', transform=ax.transAxes)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✅ 对比图已保存: {output_path}")

def main():
    parser = argparse.ArgumentParser(description='分析LIBERA和用户数据的差异')
    parser.add_argument('--libero-dir', type=str, 
                       default='/data/zijianzhang/LIBERA',
                       help='LIBERA数据目录')
    parser.add_argument('--user-dir', type=str,
                       default='/data/zijianzhang/processed_hdf5_data/put_green_square_large',
                       help='用户HDF5数据目录')
    parser.add_argument('--output', type=str,
                       default='dataset_comparison.png',
                       help='输出图片路径')
    args = parser.parse_args()
    
    # 查找LIBERA数据文件
    libero_dir = Path(args.libero_dir)
    libero_files = []
    
    # 尝试多种可能的路径
    possible_paths = [
        libero_dir / '**/*.hdf5',
        libero_dir / '**/*.h5',
        libero_dir / 'dataset' / '**/*.hdf5',
    ]
    
    for pattern in possible_paths:
        files = list(glob.glob(str(pattern), recursive=True))
        if files:
            libero_files = files
            break
    
    if not libero_files:
        # 尝试从LeRobot数据集加载
        lerobot_libero = Path('/data/zijianzhang/lerobot_dataset_large/physical-intelligence/libero')
        if lerobot_libero.exists():
            parquet_files = list(lerobot_libero.glob('**/*.parquet'))
            if parquet_files:
                print(f"⚠️  找到LeRobot格式的LIBERA数据，但需要特殊处理")
                print(f"   请使用LeRobot工具加载数据")
                # 这里可以添加LeRobot数据加载逻辑
                return
    
    if not libero_files:
        print(f"❌ 未找到LIBERA数据文件，请检查路径: {args.libero_dir}")
        return
    
    print(f"📁 找到 {len(libero_files)} 个LIBERA文件")
    libero_file = Path(libero_files[0])
    print(f"   使用: {libero_file}")
    
    # 查找用户数据文件
    user_dir = Path(args.user_dir)
    user_files = sorted(user_dir.glob('**/episode_*.hdf5'))
    
    if not user_files:
        print(f"❌ 未找到用户数据文件，请检查路径: {args.user_dir}")
        return
    
    print(f"📁 找到 {len(user_files)} 个用户数据文件")
    user_file = user_files[0]
    print(f"   使用: {user_file}")
    
    # 加载数据
    print("\n📊 加载数据...")
    try:
        libero_data = load_libero_episode(libero_file)
        print(f"✅ LIBERA数据加载成功: {len(libero_data['actions'])} 步")
    except Exception as e:
        print(f"❌ LIBERA数据加载失败: {e}")
        print(f"   尝试使用LeRobot数据集...")
        # 可以尝试其他加载方式
        return
    
    try:
        user_data = load_user_episode(user_file)
        print(f"✅ 用户数据加载成功: {len(user_data['actions'])} 步")
    except Exception as e:
        print(f"❌ 用户数据加载失败: {e}")
        return
    
    # 分析
    print("\n📈 分析数据...")
    libero_stats = analyze_actions(libero_data['actions'], libero_data['states'], 'LIBERA')
    user_stats = analyze_actions(user_data['actions'], user_data['states'], '用户')
    
    # 判断action类型
    print("\n🔍 关键发现:")
    print(f"\nLIBERA Actions统计（前6个关节）:")
    print(f"  均值范围: [{libero_stats['mean'][:6].min():.4f}, {libero_stats['mean'][:6].max():.4f}]")
    print(f"  标准差范围: [{libero_stats['std'][:6].min():.4f}, {libero_stats['std'][:6].max():.4f}]")
    print(f"  值范围: [{libero_stats['min'][:6].min():.4f}, {libero_stats['max'][:6].max():.4f}]")
    
    if 'delta_abs_mean' in libero_stats:
        print(f"  Delta绝对值均值: {libero_stats['delta_abs_mean'][:6]}")
        print(f"  ⚠️  如果delta值很小（<0.1），说明LIBERA使用的是delta actions")
    
    print(f"\n用户 Actions统计（前6个关节）:")
    print(f"  均值范围: [{user_stats['mean'][:6].min():.4f}, {user_stats['mean'][:6].max():.4f}]")
    print(f"  标准差范围: [{user_stats['std'][:6].min():.4f}, {user_stats['std'][:6].max():.4f}]")
    print(f"  值范围: [{user_stats['min'][:6].min():.4f}, {user_stats['max'][:6].max():.4f}]")
    
    if 'delta_abs_mean' in user_stats:
        print(f"  Delta绝对值均值: {user_stats['delta_abs_mean'][:6]}")
        print(f"  ⚠️  如果delta值很大（>0.5），说明用户数据使用的是absolute actions")
    
    # 判断action类型
    libero_abs_mean = np.abs(libero_stats['mean'][:6]).mean()
    user_abs_mean = np.abs(user_stats['mean'][:6]).mean()
    
    print(f"\n💡 判断:")
    if libero_abs_mean < 0.1:
        print(f"  ✅ LIBERA很可能使用delta actions（均值绝对值很小: {libero_abs_mean:.4f}）")
    else:
        print(f"  ⚠️  LIBERA可能使用absolute actions（均值绝对值较大: {libero_abs_mean:.4f}）")
    
    if user_abs_mean > 0.5:
        print(f"  ✅ 用户数据很可能使用absolute actions（均值绝对值较大: {user_abs_mean:.4f}）")
    else:
        print(f"  ⚠️  用户数据可能使用delta actions（均值绝对值较小: {user_abs_mean:.4f}）")
    
    # 估算帧率
    print(f"\n📹 帧率估算:")
    libero_fps = estimate_fps(libero_data)
    user_fps = estimate_fps(user_data)
    print(f"  LIBERA: ~{libero_fps:.1f} Hz (基于假设30秒episode)")
    print(f"  用户数据: ~{user_fps:.1f} Hz (基于假设30秒episode)")
    print(f"  ⚠️  实际帧率需要根据真实episode时长计算")
    
    # 绘制对比图
    print(f"\n📊 生成对比图...")
    output_path = Path(args.output)
    plot_comparison(libero_data, user_data, output_path)
    
    print(f"\n✅ 分析完成！")

if __name__ == '__main__':
    main()
