import numpy as np
import torch
import cv2
import os
from pathlib import Path
from tqdm import tqdm

try:
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2
except ImportError:
    print("错误：无法导入 SAM 2 库，请检查环境。")
    exit()

# ================= 核心算法 (一字不改) =================
def generate_ci_map_and_stats(masks, image_shape):
    h, w = image_shape[:2]
    overlay_count = np.zeros((h, w), dtype=np.float32)

    if len(masks) == 0:
        return overlay_count, 0.0

    for mask_data in masks:
        overlay_count[mask_data['segmentation']] += 1.0

    max_stack = np.max(overlay_count)
    if max_stack > 0:
        ci_map = overlay_count / max_stack
    else:
        ci_map = overlay_count

    return ci_map, max_stack

def enhance_tir_contrast(img_tir):
    lab = cv2.cvtColor(img_tir, cv2.COLOR_BGR2LAB)
    l_channel, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l_channel)
    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

# ================= 数据集处理函数 =================
def process_dataset(img_dir, output_dir, mask_generator, is_tir=False):
    os.makedirs(output_dir, exist_ok=True)
    image_files = [f for f in os.listdir(img_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
    
    if not image_files:
        print(f"⚠️ 警告: 目录 {img_dir} 中没有找到图像。")
        return

    for fname in tqdm(image_files, desc=f"Processing {img_dir.name}"):
        save_path = output_dir / fname.replace('.png', '.npy').replace('.jpg', '.npy')
        if save_path.exists():
            continue

        img_path = os.path.join(img_dir, fname)
        try:
            image = cv2.imread(img_path)
            if image is None: continue
            
            # 统一缩放
            image = cv2.resize(image, (640, 480))

            if is_tir:
                image = enhance_tir_contrast(image)
                
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            with torch.no_grad():
                masks = mask_generator.generate(image_rgb)
                
            ci_map, _ = generate_ci_map_and_stats(masks, image_rgb.shape)
            np.save(save_path, ci_map.astype(np.float16))
            
        except Exception as e:
            print(f"[异常] 处理 {fname} 时出错: {e}")

if __name__ == "__main__":
    # === 路径配置 ===
    DATASET_ROOT = Path("/root/autodl-tmp/Kust4K_Split")
    OUTPUT_ROOT = Path("/root/autodl-tmp/Kust4K_Priors/uncertainty_maps")

    train_rgb_dir = DATASET_ROOT / "train/RGB"
    train_tir_dir = DATASET_ROOT / "train/TIR"

    checkpoint = "/root/Code/MultiModal_Project/checkpoints/sam2.1_hiera_large.pt"
    model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("正在加载 SAM 2 模型...")
    model = build_sam2(model_cfg, checkpoint, device=device, apply_postprocessing=False)
    
    # 独立的生成器配置
    mask_generator_rgb = SAM2AutomaticMaskGenerator(
        model, points_per_side=64, points_per_batch=128,
        pred_iou_thresh=0.7, stability_score_thresh=0.75, min_mask_region_area=20
    )
    mask_generator_tir = SAM2AutomaticMaskGenerator(
        model, points_per_side=64, points_per_batch=128,
        pred_iou_thresh=0.45, stability_score_thresh=0.5, box_nms_thresh=0.8, min_mask_region_area=50
    )

    print("\n--- 开始处理 Krust4K 训练集的不确定性图 (RGB) ---")
    process_dataset(train_rgb_dir, OUTPUT_ROOT / "train/RGB", mask_generator_rgb, is_tir=False)

    print("\n--- 开始处理 Krust4K 训练集的不确定性图 (TIR) ---")
    process_dataset(train_tir_dir, OUTPUT_ROOT / "train/TIR", mask_generator_tir, is_tir=True)

    print("\n🎉 Krust4K 不确定性图生成完成！")