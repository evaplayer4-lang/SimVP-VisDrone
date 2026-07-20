import os
import cv2
import numpy as np
from tqdm import tqdm

# ========== 配置参数 ==========
DATA_ROOT = 'data/visdrone'          # VisDrone 数据根目录
TRAIN_SEQ_DIR = r'D:\git program\SimVP-Simpler-yet-Better-Video-Prediction\data\visdrone\VisDrone2019-VID-train\VisDrone2019-VID-train\sequences'
VAL_SEQ_DIR = r'D:\git program\SimVP-Simpler-yet-Better-Video-Prediction\data\visdrone\VisDrone2019-VID-val\VisDrone2019-VID-val\sequences'

OUTPUT_DIR = 'data/visdrone_processed'
IMG_SIZE = 128                       # 缩放到 128x128
INPUT_LEN = 10                       # 输入帧数
PRED_LEN = 10                        # 预测帧数
STEP = 5                             # 滑动窗口步长

# ========== 处理函数 ==========
def process_sequence(seq_path, seq_name):
    """读取一个序列的所有帧，转为灰度并归一化，返回 (N, H, W) 的 numpy 数组"""
    frames = sorted(os.listdir(seq_path))
    images = []
    for fname in frames:
        if not fname.endswith('.jpg'):
            continue
        img = cv2.imread(os.path.join(seq_path, fname), cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))   # 缩放
        img = img.astype(np.float32) / 255.0           # 归一化到 [0,1]
        images.append(img)
    images = np.array(images)  # shape: (T, H, W)
    return images

def generate_samples(images, seq_name, split):
    """从单序列图像数组中生成 (input, target) 样本并保存"""
    T = len(images)
    samples = []
    for start in range(0, T - INPUT_LEN - PRED_LEN + 1, STEP):
        x = images[start:start+INPUT_LEN]   # (10, H, W)
        y = images[start+INPUT_LEN:start+INPUT_LEN+PRED_LEN] # (10, H, W)
        # 扩展通道维度 -> (10, 1, H, W)
        x = x[:, np.newaxis, :, :]
        y = y[:, np.newaxis, :, :]
        samples.append((x, y))
    # 保存为一个 .npy 文件
    save_path = os.path.join(OUTPUT_DIR, split, f'{seq_name}.npy')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.save(save_path, np.array(samples, dtype=object))  # 存为 object 数组避免维度不匹配
    return len(samples)

def main():
    os.makedirs(os.path.join(OUTPUT_DIR, 'train'), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, 'val'), exist_ok=True)
    
    for split, seq_dir in [('train', TRAIN_SEQ_DIR), ('val', VAL_SEQ_DIR)]:
        if not os.path.exists(seq_dir):
            print(f'目录不存在: {seq_dir}，跳过')
            continue
        seq_list = [d for d in os.listdir(seq_dir) if os.path.isdir(os.path.join(seq_dir, d))]
        total_samples = 0
        for seq_name in tqdm(seq_list, desc=f'Processing {split}'):
            seq_path = os.path.join(seq_dir, seq_name)
            images = process_sequence(seq_path, seq_name)
            n = generate_samples(images, seq_name, split)
            total_samples += n
        print(f'{split} 总样本数: {total_samples}')

if __name__ == '__main__':
    main()