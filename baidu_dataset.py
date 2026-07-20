import pandas as pd
import numpy as np
import os

# ==================== 配置参数 ====================
CSV_PATH = r"E:\A研究生文献\近邻分析结果_带行人计数_complete.csv"   # 原始大CSV
COUNT_COL = "行人数量"
FID_COL = "FID"
PNAME_COL = "pname"

# 已标注图片所在的两个文件夹
TRAIN_IMG_DIR = r"D:\BaiduNetdiskDownload\training\train\images"
VAL_IMG_DIR = r"D:\BaiduNetdiskDownload\training\val\images"

# 输出路径
OUTPUT_DIR = r"E:\A研究生文献\dataset_split_final"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 参数设置
PER_BIN_SAMPLE = 500          # 低密度区间每类抽取量
C_EVAL_SIZE = 800             # C_eval 数量
BUFFER_FID = 5                # 空间隔离阈值：FID 差值 ≤ 此值的图片为禁飞区
RANDOM_SEED = 42

# 人数区间定义
bins_info = [
    ("[0]",        0, 0),
    ("[1]",        1, 1),
    ("[2]",        2, 2),
    ("[3]",        3, 3),
    ("[4-5]",      4, 5),
    ("[6-7]",      6, 7),
    ("[8-10]",     8, 10),
    ("[11-15]",    11, 15),
    ("[16-20]",    16, 20),
    ("[21-30]",    21, 30),
    ("[31-50]",    31, 50),
    ("[51+]",      51, 9999)
]
bin_order = [b[0] for b in bins_info]

# ==================== 辅助函数 ====================
def assign_bin(count):
    for label, lo, hi in bins_info:
        if lo <= count <= hi:
            return label
    return "other"

def extract_fid_from_filename(filename):
    """从文件名中提取FID"""
    base = os.path.splitext(filename)[0]
    parts = base.split('_')
    if parts:
        try:
            return int(parts[0])
        except ValueError:
            return None
    return None

# ==================== 主流程 ====================
def main():
    np.random.seed(RANDOM_SEED)
    
    # 1. 读取原始CSV
    print(">>> 1. 读取原始大盘数据...")
    df = pd.read_csv(CSV_PATH)
    if FID_COL not in df.columns or COUNT_COL not in df.columns or PNAME_COL not in df.columns:
        raise ValueError("CSV缺少必要列")
    df[FID_COL] = df[FID_COL].astype(int)
    df['bin'] = df[COUNT_COL].apply(assign_bin)
    print(f"原始 A 集共 {len(df)} 张图片。")

    # 2. 获取已标注图片的FID集合
    print("\n>>> 2. 扫描已标注图片历史资产...")
    labeled_fids = set()
    for img_dir in [TRAIN_IMG_DIR, VAL_IMG_DIR]:
        if not os.path.exists(img_dir):
            print(f"警告：文件夹不存在 {img_dir}")
            continue
        for fname in os.listdir(img_dir):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                fid = extract_fid_from_filename(fname)
                if fid is not None:
                    labeled_fids.add(fid)
    print(f"共发现已标注图片资产: {len(labeled_fids)} 张。")
    df['is_labeled'] = df[FID_COL].isin(labeled_fids)

    # 3. 【第一步核心】优先构建 C_eval 集（完美复刻原始分布）
    print("\n>>> 3. [核心重构] 优先抽取 C_eval 测试集...")
    orig_bin_props = df['bin'].value_counts(normalize=True).reindex(bin_order).fillna(0)
    alloc = {}
    for b in bin_order:
        n = int(round(orig_bin_props[b] * C_EVAL_SIZE))
        alloc[b] = max(1, n) if orig_bin_props[b] > 0 else 0
    
    # 调整四舍五入带来的误差，凑齐精准的 800 张
    diff = C_EVAL_SIZE - sum(alloc.values())
    sorted_bins_by_prop = sorted(bin_order, key=lambda x: orig_bin_props[x], reverse=True)
    i = 0
    while diff != 0:
        b = sorted_bins_by_prop[i % len(sorted_bins_by_prop)]
        if diff > 0 and alloc[b] < len(df[df['bin'] == b]):
            alloc[b] += 1
            diff -= 1
        elif diff < 0 and alloc[b] > 1:
            alloc[b] -= 1
            diff += 1
        i += 1

    # 实际执行 C_eval 的抽取
    c_eval_fids = []
    for b in bin_order:
        need = alloc[b]
        pool = df[df['bin'] == b]
        if need > 0:
            chosen = pool.sample(n=need, random_state=RANDOM_SEED)[FID_COL].tolist()
            c_eval_fids.extend(chosen)
    
    c_eval_df = df[df[FID_COL].isin(c_eval_fids)][[FID_COL, PNAME_COL, 'bin']]
    c_eval_path = os.path.join(OUTPUT_DIR, "C_eval.csv")
    c_eval_df.to_csv(c_eval_path, index=False)
    print(f"成功生成 C_eval 测试集！共 {len(c_eval_df)} 张，已保存至: {c_eval_path}")

    # 4. 【第二步核心】建立 C_eval 空间隔离禁飞区
    print("\n>>> 4. [核心重构] 划定空间隔离禁飞区...")
    quarantine_fids = set()
    for c_fid in c_eval_fids:
        # 将 C_eval 图片及其前后 BUFFER_FID 张全部加入隔离区
        for offset in range(-BUFFER_FID, BUFFER_FID + 1):
            quarantine_fids.add(c_fid + offset)
    
    print(f"已建立绝对隔离区。因 C_eval 及前后缓冲，共有 {len(quarantine_fids)} 个 FID 被禁止进入 B 集。")

    # 5. 【第三步核心】在安全池中构建均衡的 B 集
    print("\n>>> 5. [核心重构] 在安全池中组建均衡分布的 B 集...")
    # 定义绝对安全池（剔除了所有的禁飞区）
    safe_df = df[~df[FID_COL].isin(quarantine_fids)]
    print(f"剩余可用安全图片池: {len(safe_df)} 张。")

    b_fid_set = set()
    need_label_fids = set()
    
    for label, lo, hi in bins_info:
        is_tail = (lo >= 11)
        safe_bin_pool = safe_df[safe_df['bin'] == label]
        total_in_safe_bin = len(safe_bin_pool)
        
        # 确定当前区间的抽取目标
        if is_tail:
            target = total_in_safe_bin  # 尾部全取
        else:
            target = min(PER_BIN_SAMPLE, total_in_safe_bin)  # 低密度取 500
            
        if target == 0:
            continue

        # A. 优先从安全池里“已经标注过”的数据中抽取，节约人力
        safe_labeled = safe_bin_pool[safe_bin_pool['is_labeled']][FID_COL].tolist()
        taken_from_labeled = min(len(safe_labeled), target)
        
        if taken_from_labeled > 0:
            chosen_labeled = np.random.choice(safe_labeled, size=taken_from_labeled, replace=False).tolist()
            b_fid_set.update(chosen_labeled)
            
        # B. 如果已标注的数据不够目标配额，再从安全池的“未标注”数据中盲抽补齐
        need_more = target - taken_from_labeled
        if need_more > 0:
            safe_unlabeled = safe_bin_pool[~safe_bin_pool['is_labeled']]
            # 防止极少见的未标注也不够用的情况
            if need_more > len(safe_unlabeled):
                print(f"  -> 提示：区间 {label} 安全数据耗尽。需要 {need_more} 张，只剩 {len(safe_unlabeled)} 张。")
                need_more = len(safe_unlabeled)
                
            if need_more > 0:
                chosen_new = safe_unlabeled.sample(n=need_more, random_state=RANDOM_SEED)[FID_COL].tolist()
                b_fid_set.update(chosen_new)
                need_label_fids.update(chosen_new) # 记录需要人工新标的图

    print(f"\nB集组装完毕！最终 B 集总量: {len(b_fid_set)} 张。")
    print(f"其中：直接复用历史已标资产: {len(b_fid_set.intersection(labeled_fids))} 张。")
    print(f"需投入人工进行新标注: {len(need_label_fids)} 张。")

    # 6. 保存 B 集与待标注名单
    print("\n>>> 6. 输出结果文件...")
    # 输出待标注名单
    to_label_df = df[df[FID_COL].isin(need_label_fids)][[FID_COL, PNAME_COL, 'bin']]
    to_label_path = os.path.join(OUTPUT_DIR, "to_label.csv")
    to_label_df.to_csv(to_label_path, index=False)
    
    # 输出完整 B 集名单
    b_full_df = df[df[FID_COL].isin(b_fid_set)][[FID_COL, PNAME_COL, 'bin', 'is_labeled']]
    b_full_path = os.path.join(OUTPUT_DIR, "B_set_full.csv")
    b_full_df.to_csv(b_full_path, index=False)
    
    print(f" - 需要新标注的清单已保存: {to_label_path}")
    print(f" - B 集完整清单已保存: {b_full_path}")
    print("\n数据集科学拆分已全部完成！")

if __name__ == "__main__":
    main()