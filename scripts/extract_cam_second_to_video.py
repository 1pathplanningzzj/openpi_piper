#!/usr/bin/env python3
"""
从pkl文件中提取cam_second图像并生成视频的脚本
"""

import os
import pickle
import numpy as np
import cv2
import zipfile
import argparse
from pathlib import Path
from PIL import Image
import tempfile
import shutil


def load_data(pkl_path):
    """加载pickle数据文件"""
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    return data


def extract_cam_second_images(data):
    """从pkl数据中提取cam_second图像"""
    try:
        cam_second_images = data['/observations/images/cam_second']
        return cam_second_images
    except KeyError:
        print(f"警告: 文件中没有找到'/observations/images/cam_second'键")
        return None


def process_image(image_array):
    """处理图像数组，确保格式正确"""
    # 确保图像数据类型正确
    if image_array.dtype != np.uint8:
        image_array = (image_array * 255).astype(np.uint8)
    
    # 处理图像通道
    if len(image_array.shape) == 3:
        channels = image_array.shape[2]
        if channels == 4:  # RGBA格式
            # 去掉alpha通道，转换为RGB
            image_array = cv2.cvtColor(image_array, cv2.COLOR_RGBA2RGB)
            # 然后转换为BGR（OpenCV使用BGR）
            image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
        elif channels == 3:  # RGB格式
            # 转换为BGR（OpenCV使用BGR）
            image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
    
    return image_array


def create_video_from_images(images, output_path, fps=15, bitrate="500k"):
    """
    从图像序列创建视频
    
    Args:
        images: 图像序列列表
        output_path: 输出视频路径
        fps: 帧率
        bitrate: 视频码率
    """
    if not images:
        print("错误: 没有图像可以创建视频")
        return False
    
    # 图像质量检查
    first_img = images[0]
    height, width = first_img.shape[:2]
    
    # 检查所有图像尺寸是否一致
    for i, img in enumerate(images):
        img_height, img_width = img.shape[:2]
        if img_height != height or img_width != width:
            print(f"警告: 第 {i+1} 帧图像尺寸与第一帧不一致 ({img_width}x{img_height} vs {width}x{height})，跳过该帧")
            continue
    
    # 设置视频编码器和参数
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (width, height)
    )
    
    if not video_writer.isOpened():
        print(f"错误: 无法创建视频文件 {output_path}")
        return False
    
    # 写入每一帧
    for i, img in enumerate(images):
        processed_img = process_image(img)
        video_writer.write(processed_img)
        if (i + 1) % 50 == 0:
            print(f"已处理 {i+1}/{len(images)} 帧")
    
    video_writer.release()
    
    # 使用ffmpeg重新编码以设置码率
    temp_path = output_path + ".temp.mp4"
    shutil.move(output_path, temp_path)
    
    # 优化ffmpeg命令，确保生成有效视频
    cmd = f"ffmpeg -i {temp_path} -b:v {bitrate} -c:v libx264 -crf 23 -vf \"format=yuv420p\" -movflags +faststart {output_path} -y"
    
    # 执行命令并检查结果
    result = os.system(cmd)
    
    if result != 0:
        print(f"错误: ffmpeg命令执行失败，退出码: {result}")
        print(f"命令: {cmd}")
        # 清理临时文件
        if os.path.exists(temp_path):
            os.remove(temp_path)
        return False
    
    # 删除临时文件
    os.remove(temp_path)
    
    # 验证生成的视频文件是否有效
    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        print(f"视频已保存到: {output_path}")
        return True
    else:
        print(f"错误: 生成的视频文件无效或为空: {output_path}")
        return False


def process_pkl_file(pkl_path, output_dir, fps=15, bitrate="500k"):
    """
    处理单个pkl文件，提取cam_second图像并生成视频
    
    Args:
        pkl_path: pkl文件路径
        output_dir: 输出目录
        fps: 帧率
        bitrate: 视频码率
    
    Returns:
        生成的视频文件路径
    """
    print(f"正在处理文件: {pkl_path}")
    
    # 加载数据
    data = load_data(pkl_path)
    
    # 提取cam_second图像
    images = extract_cam_second_images(data)
    if images is None:
        print(f"跳过文件 {pkl_path}: 没有找到cam_second图像")
        return None
    
    # 创建输出文件名
    pkl_filename = os.path.basename(pkl_path)
    video_filename = pkl_filename.replace('.pkl', '.mp4')
    video_path = os.path.join(output_dir, video_filename)
    
    # 创建视频
    success = create_video_from_images(images, video_path, fps, bitrate)
    
    if success:
        return video_path
    else:
        return None


def create_zip_archive(video_files, zip_path):
    """
    创建包含所有视频文件的zip压缩包
    
    Args:
        video_files: 视频文件路径列表
        zip_path: 输出zip文件路径
    """
    print(f"正在创建zip压缩包: {zip_path}")
    
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for video_file in video_files:
            if video_file and os.path.exists(video_file):
                # 在zip中使用文件名，不包含路径
                arcname = os.path.basename(video_file)
                zipf.write(video_file, arcname)
                print(f"已添加到zip: {arcname}")
    
    print(f"Zip压缩包已创建: {zip_path}")


def test_mode():
    """测试模式，只处理一个pkl文件"""
    print("运行测试模式...")
    
    # 测试参数
    input_dir = '/root/autodl-tmp/aloha_arm_only_1204_trimmed/part_down'
    output_dir = './test_output'
    zip_path = './test_cam_second_videos.zip'
    fps = 15
    bitrate = "500k"
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 只处理第一个pkl文件作为测试
    pkl_files = []
    for file in os.listdir(input_dir):
        if file.endswith('.pkl'):
            pkl_files.append(os.path.join(input_dir, file))
            if len(pkl_files) >= 1:  # 只处理第一个文件作为测试
                break
    
    if not pkl_files:
        print("没有找到pkl文件")
        return
    
    print(f"测试处理文件: {pkl_files[0]}")
    
    # 处理pkl文件
    video_path = process_pkl_file(pkl_files[0], output_dir, fps, bitrate)
    
    if video_path:
        print(f"成功生成视频: {video_path}")
        
        # 创建zip压缩包
        create_zip_archive([video_path], zip_path)
        print(f"视频已打包到: {zip_path}")
        
        # 删除输出文件夹
        try:
            import shutil
            shutil.rmtree(output_dir)
            print(f"已删除输出文件夹: {output_dir}")
        except Exception as e:
            print(f"删除输出文件夹失败: {e}")
    else:
        print("生成视频失败")


def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='从pkl文件中提取cam_second图像并生成视频')
    parser.add_argument('--input_dir', type=str, 
                        default='/root/autodl-tmp/aloha_arm_only_1204_trimmed/full_down',
                        help='包含pkl文件的输入目录')
    parser.add_argument('--output_dir', type=str, default='./output',
                        help='输出视频目录')
    parser.add_argument('--zip_path', type=str, default='./cam_second_videos.zip',
                        help='输出zip文件路径')
    parser.add_argument('--fps', type=int, default=15,
                        help='视频帧率 (默认: 15)')
    parser.add_argument('--bitrate', type=str, default="500k",
                        help='视频码率 (默认: 500k)')
    parser.add_argument('--test', action='store_true',
                        help='运行测试模式，只处理一个pkl文件')
    
    args = parser.parse_args()
    
    # 如果指定了测试模式，运行测试
    if args.test:
        test_mode()
        return
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 查找所有pkl文件
    pkl_files = []
    for file in os.listdir(args.input_dir):
        if file.endswith('.pkl'):
            pkl_files.append(os.path.join(args.input_dir, file))
    
    print(f"找到 {len(pkl_files)} 个pkl文件")
    
    # 处理所有pkl文件
    video_files = []
    for pkl_file in pkl_files:
        video_path = process_pkl_file(pkl_file, args.output_dir, args.fps, args.bitrate)
        if video_path:
            video_files.append(video_path)
    
    print(f"成功生成 {len(video_files)} 个视频文件")
    
    # 创建zip压缩包
    if video_files:
        create_zip_archive(video_files, args.zip_path)
        print(f"所有视频已打包到: {args.zip_path}")
        
        # 删除输出文件夹
        try:
            import shutil
            shutil.rmtree(args.output_dir)
            print(f"已删除输出文件夹: {args.output_dir}")
        except Exception as e:
            print(f"删除输出文件夹失败: {e}")
    else:
        print("没有生成任何视频文件")


if __name__ == "__main__":
    main()