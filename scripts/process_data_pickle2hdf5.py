import sys

import os
import h5py
import numpy as np
import pickle
import cv2
import argparse
import yaml, json
from tqdm import tqdm

DOWN_INST = ["Move the robotic arm, and actuate the end-effector to press the elevator's DOWN call button.", 'Arm to elevator; press DOWN button.', 'Move arm, actuate gripper on DOWN call.', 'Navigate to elevator, push DOWN.', 'Go to DOWN button, actuate end-effector.', 'Manipulator: approach, press DOWN.', 'Execute press sequence on DOWN call.', 'Arm moves, press elevator down.', 'Target DOWN button; execute press.', 'Press DOWN button with manipulator.', 'Extend the manipulator assembly, then initiate the gripper to engage the DOWN button.']
UP_INST = ["Move the robotic arm, and actuate the end-effector to press the elevator's UP call button.", 'Arm to elevator; press UP button.', 'Move arm, actuate gripper on UP call.', 'Navigate to elevator, push UP.', 'Go to UP button, actuate end-effector.', 'Manipulator: approach, press UP.', 'Execute press sequence on UP call.', 'Arm moves, press elevator up.', 'Target UP button; execute press.', 'Press UP button with manipulator.', 'Extend the manipulator assembly, then initiate the gripper to engage the UP button.']

'''
在 episode_xx.pkl 文件中，除了包括一条轨迹的信息，还加入10条 instruction : data['instructions'] 是一个列表
'''

# 简单的时间平滑，用于让关节轨迹更“丝滑”，减少高频抖动
# 注意：这里只对 qpos 做滑动平均，不改变时间长度，也保持和图像帧一一对应
SMOOTH_WINDOW = 5  # 平滑窗口（帧数），>1 时启用平滑，例如 3 或 5


def smooth_qpos(qpos: np.ndarray, window: int = SMOOTH_WINDOW) -> np.ndarray:
    """
    对 qpos 做简单滑动平均平滑，不改变轨迹长度。
    Args:
        qpos: (T, D) 的关节位置序列
        window: 滑动窗口大小，必须为正整数
    Returns:
        smoothed_qpos: 同形状的平滑后轨迹
    """
    if window is None or window <= 1:
        return qpos.astype(np.float32)

    kernel = np.ones(window, dtype=np.float32) / float(window)
    T, D = qpos.shape
    smoothed = np.empty_like(qpos, dtype=np.float32)

    # 对每个关节维度独立做一维卷积，使用 'same' 模式保持长度不变
    for j in range(D):
        smoothed[:, j] = np.convolve(qpos[:, j], kernel, mode="same")

    return smoothed


def images_encoding(imgs):
    encode_data = []
    padded_data = []
    max_len = 0
    for i in range(len(imgs)):
        success, encoded_image = cv2.imencode(".jpg", imgs[i])
        jpeg_data = encoded_image.tobytes()
        encode_data.append(jpeg_data)
        max_len = max(max_len, len(jpeg_data))
    # padding
    for i in range(len(imgs)):
        padded_data.append(encode_data[i].ljust(max_len, b"\0"))
    return encode_data, max_len


def data_transform(path, save_path, instruction=None):

    if not os.path.exists(save_path):
        os.makedirs(save_path)

    pkl_file_name_list = [item for item in os.listdir(path) if item.endswith(".pkl")]
    num = len(pkl_file_name_list)

    for idx, pkl_file_name in tqdm(enumerate(pkl_file_name_list), total=num):
        #print(f"process {idx+1}/{num} pkl file: {pkl_file_name}")
        pkl_path = os.path.join(path, pkl_file_name)
        with open(pkl_path, "rb") as f:
            trj_data = pickle.load(f)
        
        os.makedirs(os.path.join(save_path, f"episode_{idx}"), exist_ok=True)

        # 处理instructions字段，如果缺失则根据文件路径判断
        if 'instructions' in trj_data and trj_data['instructions']:
            instructions = trj_data['instructions']
        else:
            if instruction:
                instructions = [instruction]
            # 根据文件路径判断使用哪个指令
            elif 'up' in pkl_path.lower():
                instructions = UP_INST
                print(f"⚠️ instructions字段缺失，根据路径'{pkl_path}'使用UP_INST")
            elif 'down' in pkl_path.lower():
                instructions = DOWN_INST
                print(f"⚠️ instructions字段缺失，根据路径'{pkl_path}'使用DOWN_INST")
            else:
                raise ValueError(f"无法从路径'{pkl_path}'判断指令类型，路径中既不包含'up'也不包含'down'")
        
        with open(os.path.join(save_path, f"episode_{idx}/instructions.json"), 'w') as f_instr:
            json.dump({'instructions': instructions}, f_instr)

        # 读取原始 qpos，并做一次时间平滑，让后续的绝对 → delta 转换更接近 LIBERO 的“丝滑”风格
        qpos_all = np.array(trj_data['/observations/qpos'], dtype=np.float32)
        qpos_all = smooth_qpos(qpos_all, window=SMOOTH_WINDOW)

        left_gripper_all = qpos_all[:, 6].tolist()
        left_arm_all = qpos_all[:, :6].tolist()
        right_gripper_all = qpos_all[:, 6].tolist()
        right_arm_all = qpos_all[:, :6].tolist()

        image_dict_all = {"head_camera": [], "left_camera": [], "right_camera": []}
        for img in trj_data['/observations/images/cam_second']:
            image_dict_all["head_camera"].append(img[:,:, 0:3])
        for img in trj_data['/observations/images/cam_main']:
            image_dict_all["left_camera"].append(img)
            image_dict_all["right_camera"].append(img)
        
        qpos = []
        actions = []
        cam_high = []
        cam_right_wrist = []
        cam_left_wrist = []
        left_arm_dim = []
        right_arm_dim = []

        for j in range(0, len(left_gripper_all)):

            left_gripper, left_arm, right_gripper, right_arm = (
                left_gripper_all[j],
                left_arm_all[j],
                right_gripper_all[j],
                right_arm_all[j],
            )

            state = np.array(left_arm + [left_gripper])  # joints angle

            state = state.astype(np.float32)

            if j != len(left_gripper_all) - 1:
                qpos.append(state)

                camera_high = image_dict_all["head_camera"][j]
                camera_left = image_dict_all["left_camera"][j]
                camera_right = image_dict_all["right_camera"][j]

            
                cam_high.append(cv2.resize(camera_high, (640, 480)))
                cam_right_wrist.append(cv2.resize(camera_right, (640, 480)))
                cam_left_wrist.append(cv2.resize(camera_left, (640, 480)))

            if j != 0:
                action = state
                actions.append(action)
                left_arm_dim.append(len(left_arm))
                right_arm_dim.append(len(right_arm))
            
        hdf5path = os.path.join(save_path, f"episode_{idx}/episode_{idx}.hdf5")

        with h5py.File(hdf5path, "w") as f:
            f.create_dataset("action", data=np.array(actions))
            obs = f.create_group("observations")
            obs.create_dataset("qpos", data=np.array(qpos))
            obs.create_dataset("left_arm_dim", data=np.array(left_arm_dim))
            obs.create_dataset("right_arm_dim", data=np.array(right_arm_dim))

            image = obs.create_group("images")

            cam_high_enc, len_high = images_encoding(cam_high)
            cam_right_wrist_enc, len_right = images_encoding(cam_right_wrist)
            cam_left_wrist_enc, len_left = images_encoding(cam_left_wrist)
            image.create_dataset("cam_high", data=cam_high_enc, dtype=f"S{len_high}")
            image.create_dataset("cam_left_wrist", data=cam_left_wrist_enc, dtype=f"S{len_left}")
            # image.create_dataset("cam_right_wrist", data=cam_right_wrist_enc, dtype=f"S{len_right}")

    return num

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process some episodes.")
    parser.add_argument(
        "--task_name",
        type=str,
        default="my_real_robot_task",
        help="The name of the task (e.g., beat_block_hammer)",
    )
    parser.add_argument('--load_dir', type=str, default='/data/zijianzhang/real_robot_data/',
                        help='Directory containing pickle files')
    parser.add_argument("--setting", type=str, default='pi0')
    parser.add_argument(
        "--expert_data_num",
        type=int,
        default=1000,
        help="Number of episodes to process (e.g., 50)",
    )

    args = parser.parse_args()

    task_name = args.task_name
    
    setting = args.setting
    expert_data_num = args.expert_data_num
    load_dir = args.load_dir
    target_dir = f"/data/zijianzhang/processed_hdf5_data/{task_name}"
    begin = data_transform(
        load_dir,
        target_dir,
        instruction=task_name
    )






