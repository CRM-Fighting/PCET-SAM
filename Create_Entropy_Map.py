import numpy as np
import torch
import cv2
import os
import gc
from pathlib import Path
from tqdm import tqdm

# --- 尝试导入 SAM 2 ---
try:
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2
except ImportError:
    print("错误：无法导入 SAM 2 库。请确保已安装。")
    exit()

# ================= 配置区域 =================
# 数据集与输出路径
DATASET_ROOT = Path("/root/autodl-tmp/Kust4K_Split")
OUTPUT_ROOT = Path("/root/autodl-tmp/Kust4K_Priors/entropy_maps") # 统一放在 Kust4K_Priors 下方便管理

# 模型权重
CHECKPOINT = "/root/Code/MultiModal_Project/checkpoints/sam2.1_hiera_large.pt"
MODEL_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"

# 【要求修改】：去除了 stage1，仅保留后续阶段
TOKEN_SIZES = {'stage2': 8, 'stage3': 16, 'stage4': 32}
IMG_W, IMG_H = 640, 480
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Dataset Path: {DATASET_ROOT}")
print(f"Output Path:  {OUTPUT_ROOT}")
print("-" * 50)

# ================= 核心算法 (一字不改) =================
def simple_mask_overlay(masks, image_shape):
    overlay = np.zeros(image_shape[:2], dtype=np.int32)
    if len(masks) == 0: return overlay
    for mask_data in masks:
        overlay[mask_data['segmentation']] += 1
    return overlay

def calculate_token_entropy(token):
    values, counts = np.unique(token, return_counts=True)
    probabilities = counts / counts.sum()
    probabilities = probabilities[probabilities > 0]
    if len(probabilities) == 0: return 0.0
    return -np.sum(probabilities * np.log2(probabilities))

def create_entropy_map(heatmap, token_size):
    H, W = heatmap.shape
    num_h = H // token_size
    num_w = W // token_size
    tokens = heatmap.reshape(num_h, token_size, num_w, token_size).transpose(0, 2, 1, 3)
    entropy_map = np.zeros((num_h, num_w), dtype=np.float32)
    for i in range(num_h):
        for j in range(num_w):
            entropy_map[i, j] = calculate_token_entropy(tokens[i, j])
    return entropy_map

# ================= TIR 增强算法 (V2 引入) =================
def enhance_tir_contrast(img_tir):
    lab = cv2.cvtColor(img_tir, cv2.COLOR_BGR2LAB)
    l_channel, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l_channel)
    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

# ================= 核心处理逻辑 =================
def process_subset(subset_name, mask_generator_rgb, mask_generator_tir):
    rgb_dir = DATASET_ROOT / subset_name / "RGB"
    tir_dir = DATASET_ROOT / subset_name / "TIR"

    if not rgb_dir.exists() or not tir_dir.exists():
        print(f"跳过 {subset_name}: 找不到 RGB 或 TIR 文件夹。")
        return

    print(f"开始生成数据集: {subset_name} 的 RGB 和 TIR 熵图")

    rgb_output_dirs, tir_output_dirs = {}, {}
    for stage in TOKEN_SIZES.keys():
        d_rgb = OUTPUT_ROOT / subset_name / "RGB" / stage
        d_rgb.mkdir(parents=True, exist_ok=True)
        rgb_output_dirs[stage] = d_rgb

        d_tir = OUTPUT_ROOT / subset_name / "TIR" / stage
        d_tir.mkdir(parents=True, exist_ok=True)
        tir_output_dirs[stage] = d_tir

    files = sorted([f for f in os.listdir(rgb_dir) if f.endswith(('.png', '.jpg'))])

    for fname in tqdm(files, desc=f"Processing {subset_name}"):
        save_name_npy = Path(fname).stem + ".npy"

        # 断点续传检查
        if (rgb_output_dirs['stage2'] / save_name_npy).exists():
            continue

        path_rgb = rgb_dir / fname
        path_tir = tir_dir / fname

        try:
            img_rgb = cv2.imread(str(path_rgb))
            img_tir = cv2.imread(str(path_tir))
            if img_rgb is None or img_tir is None: continue

            img_rgb = cv2.resize(img_rgb, (IMG_W, IMG_H))
            img_tir = cv2.resize(img_tir, (IMG_W, IMG_H))

            img_rgb_sam = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2RGB)
            img_tir_enhanced = enhance_tir_contrast(img_tir)
            img_tir_sam = cv2.cvtColor(img_tir_enhanced, cv2.COLOR_BGR2RGB)

            # === 分别调用独立的生成器进行推理 ===
            with torch.no_grad():
                masks_rgb = mask_generator_rgb.generate(img_rgb_sam)
                masks_tir = mask_generator_tir.generate(img_tir_sam)

            heatmap_rgb = simple_mask_overlay(masks_rgb, (IMG_H, IMG_W))
            heatmap_tir = simple_mask_overlay(masks_tir, (IMG_H, IMG_W))

            # === 计算并保存 (只保存指定阶段) ===
            for stage_name, token_size in TOKEN_SIZES.items():
                map_rgb = create_entropy_map(heatmap_rgb, token_size)
                map_tir = create_entropy_map(heatmap_tir, token_size)

                np.save(rgb_output_dirs[stage_name] / save_name_npy, map_rgb)
                np.save(tir_output_dirs[stage_name] / save_name_npy, map_tir)

            del masks_rgb, masks_tir, heatmap_rgb, heatmap_tir, map_rgb, map_tir
            torch.cuda.empty_cache()
            gc.collect()

        except Exception as e:
            print(f"Error {fname}: {e}")
            torch.cuda.empty_cache()
            gc.collect()
            continue

if __name__ == "__main__":
    # 【要求修改】：仅处理 train 和 val
    TARGET_SUBSETS = ["train", "val"]

    print(f"正在加载 SAM 2 Large 模型...")
    model = build_sam2(str(MODEL_CFG), str(CHECKPOINT), device=DEVICE, apply_postprocessing=False)

    # V2版：独立的 RGB 严格生成器
    mask_generator_rgb = SAM2AutomaticMaskGenerator(
        model, points_per_side=64, points_per_batch=128,
        pred_iou_thresh=0.7, stability_score_thresh=0.75, min_mask_region_area=20
    )
    # V2版：独立的 TIR 宽容生成器
    mask_generator_tir = SAM2AutomaticMaskGenerator(
        model, points_per_side=64, points_per_batch=128,
        pred_iou_thresh=0.45, stability_score_thresh=0.5, box_nms_thresh=0.8, min_mask_region_area=50
    )

    for subset in TARGET_SUBSETS:
        print(f"\n>>> 开始处理 {subset} 集 ...")
        process_subset(subset, mask_generator_rgb, mask_generator_tir)

    print("\n🎉 所有熵图生成完成！")