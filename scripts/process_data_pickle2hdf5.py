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


def data_transform(path, save_path):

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
            # 根据文件路径判断使用哪个指令
            if 'up' in pkl_path.lower():
                instructions = UP_INST
                print(f"⚠️ instructions字段缺失，根据路径'{pkl_path}'使用UP_INST")
            elif 'down' in pkl_path.lower():
                instructions = DOWN_INST
                print(f"⚠️ instructions字段缺失，根据路径'{pkl_path}'使用DOWN_INST")
            else:
                raise ValueError(f"无法从路径'{pkl_path}'判断指令类型，路径中既不包含'up'也不包含'down'")
        
        with open(os.path.join(save_path, f"episode_{idx}/instructions.json"), 'w') as f_instr:
            json.dump({'instructions': instructions}, f_instr)

        left_gripper_all = np.array(trj_data['/observations/qpos'])[:, 6].tolist()
        left_arm_all = np.array(trj_data['/observations/qpos'])[:, :6].tolist()
        right_gripper_all = np.array(trj_data['/observations/qpos'])[:, 6].tolist()
        right_arm_all = np.array(trj_data['/observations/qpos'])[:, :6].tolist()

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
            image.create_dataset("cam_right_wrist", data=cam_right_wrist_enc, dtype=f"S{len_right}")
            image.create_dataset("cam_left_wrist", data=cam_left_wrist_enc, dtype=f"S{len_left}")

    return num

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process some episodes.")
    parser.add_argument(
        "--task_name",
        type=str,
        default="down",                                                                                      #TODO                  
        help="The name of the task (e.g., beat_block_hammer)",
    )
    parser.add_argument('--load_dir', type=str, default='/root/autodl-tmp/aloha_arm_only_1126_trimmed/down', # TODO
                        help='Directory containing pickle files')
    parser.add_argument("--setting", type=str, default='pi0')
    parser.add_argument(
        "--expert_data_num",
        type=int,
        default=100,                                                                             
        help="Number of episodes to process (e.g., 50)",
    )

    args = parser.parse_args()

    task_name = args.task_name
    
    setting = args.setting
    expert_data_num = args.expert_data_num
    load_dir = args.load_dir
    target_dir = f"/root/autodl-tmp/aloha_arm_only_1126_trimmed_process_data/{task_name}-{setting}-{expert_data_num}"               #TODO
    begin = data_transform(
        load_dir,
        target_dir,
    )






