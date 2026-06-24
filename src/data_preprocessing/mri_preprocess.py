import os
import sys
import glob
import ants
import torch
import nibabel as nib
import numpy as np

# ============================================================
# 1. 模块导入与环境配置
# ============================================================
try:
    import HD_BET
    from HD_BET.hd_bet_prediction import hdbet_predict, get_hdbet_predictor
    print("✅ HD-BET 模块导入成功")
except ImportError:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    SRC_DIR = os.path.dirname(BASE_DIR)
    if SRC_DIR not in sys.path:
        sys.path.append(SRC_DIR)
    from HD_BET.hd_bet_prediction import hdbet_predict, get_hdbet_predictor

# 路径配置

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_PATH = os.path.normpath(os.path.join(BASE_DIR, "..",  "MNI152_T1_1mm_brain.nii.gz"))

INPUT_DIR = r"I:\Nico\ADNI_Multpredict\data\raw\MRI_Nii_3\MRI_Nii_5"
OUTPUT_DIR = r"I:\Nico\ADNI_Multpredict\data\result\MRI_Nii_5"

# ============================================================
# 2. 核心处理函数
# ============================================================
def process_mri(input_file, hdbet_predictor):
    file_name = os.path.basename(input_file).replace(".nii.gz", "")
    
    # 定义最终生成文件路径，用于检查是否处理过
    sample_out_dir = os.path.join(OUTPUT_DIR, file_name)
    norm_out = os.path.join(sample_out_dir, f"{file_name}_norm.nii.gz")
    
    # --- 新增：全局断点检查 ---
    if os.path.exists(norm_out):
        # 如果最终产物已存在，证明该数据已完整处理过
        return "skipped"

    print(f"\n>>> 正在处理: {file_name}")
    
    matrix_dir = os.path.join(sample_out_dir, "transforms") 
    os.makedirs(matrix_dir, exist_ok=True)

    # --- Step 1: Reorient ---
    reorient_out = os.path.join(sample_out_dir, f"{file_name}_reorient.nii.gz")
    if not os.path.exists(reorient_out):
        print("   [1/5] 正在重定向方向 (Reorient)...")
        img = nib.load(input_file)
        nib.save(nib.as_closest_canonical(img), reorient_out)

    # --- Step 2: Skull Stripping ---
    brain_out = os.path.join(sample_out_dir, f"{file_name}_brain.nii.gz")
    if not os.path.exists(brain_out):
        print("   [2/5] 正在剥离颅骨 (HD-BET)...")
        hdbet_predict(reorient_out, brain_out, hdbet_predictor)

    # --- Step 3: Registration & Saving Matrices ---
    final_mni_out = os.path.join(sample_out_dir, f"{file_name}_final_mni.nii.gz")
    if not os.path.exists(final_mni_out):
        print("   [3/5] 正在进行 SyN 配准并导出变换矩阵...")
        moving = ants.image_read(brain_out)
        fixed = ants.image_read(TEMPLATE_PATH)
        
        # N4 校正
        moving_n4 = ants.n4_bias_field_correction(moving)
        
        # 执行配准
        out_prefix = os.path.join(matrix_dir, f"{file_name}_to_MNI_")
        reg = ants.registration(
            fixed=fixed, 
            moving=moving_n4, 
            type_of_transform='SyN',
            outprefix=out_prefix
        )
        
        # 保存配准后的图像
        ants.image_write(reg['warpedmovout'], final_mni_out)
        print(f"   ✅ 矩阵及配准图像已保存")
    else:
        print("   [3/5] 跳过配准 (结果已存在)")

    # --- Step 4: Intensity Normalization (Z-Score) ---
    if not os.path.exists(norm_out):
        print("   [4/5] 正在执行 Z-Score 归一化...")
        img_mni = ants.image_read(final_mni_out)
        data = img_mni.numpy()
        mask = data > 0
        if np.any(mask):
            data[mask] = (data[mask] - data[mask].mean()) / data[mask].std()
        
        norm_img = ants.from_numpy(data, origin=img_mni.origin, spacing=img_mni.spacing, direction=img_mni.direction)
        ants.image_write(norm_img, norm_out)
    
    return "processed"

# ============================================================
# 3. 程序入口
# ============================================================
if __name__ == "__main__":
    if not os.path.exists(TEMPLATE_PATH):
        print(f"❌ 找不到模板: {TEMPLATE_PATH}")
        sys.exit(1)

    # 扫描待处理文件
    mri_list = glob.glob(os.path.join(INPUT_DIR, "*.nii.gz"))
    total_count = len(mri_list)
    print(f"🔍 库中共有 {total_count} 个样本")

    print("🚀 初始化 HD-BET 预测器 (加载权重)...")
    predictor = get_hdbet_predictor(use_tta=True, device=torch.device('cuda'), verbose=False)

    processed_now = 0
    skipped_count = 0

    for i, mri_file in enumerate(mri_list):
        try:
            # 执行处理逻辑
            status = process_mri(mri_file, predictor)
            
            if status == "skipped":
                skipped_count += 1
            else:
                processed_now += 1
                print(f"--- 进度更新: [{i+1}/{total_count}] ---")
                
        except Exception as e:
            print(f"❌ 出错: {mri_file} -> {e}")

    print("\n" + "="*30)
    print(f"✅ 任务报告:")
    print(f"   - 总计数据: {total_count}")
    print(f"   - 跳过(已处理): {skipped_count}")
    print(f"   - 本次实际处理: {processed_now}")
    print("="*30)