import os
import re
import glob
import ants
import torch
from datetime import datetime
import pandas as pd

import nibabel as nib
import numpy as np
import ants
## 安全加载函数
def load_pet_safely(file_path):
    """
    不经过磁盘中转，直接在内存中完成 4D->3D 转换和对象构建
    """
    try:
        # 1. 使用 nibabel 加载
        img_nib = nib.load(file_path)
        data = img_nib.get_fdata()
        header = img_nib.header
        
        # 2. 处理维度 (4D -> 3D)
        if len(data.shape) == 4:
            # print(f"   💡 内存处理 4D 数据...")
            data = np.mean(data, axis=-1)
        
        # 3. 核心：从内存直接构造 ants 图像
        # 我们需要从原图中提取 spacing (分辨率) 和 origin (原点)
        spacing = header.get_zooms()[:3]
        # 获取 qform 或 sform 矩阵的 origin
        origin = img_nib.affine[:3, 3]
        # 获取方向矩阵 (Direction Matrix)
        direction = img_nib.affine[:3, :3] / spacing
        
        # 构造对象
        img_ants = ants.from_numpy(
            data.astype('float32'), 
            origin=list(origin),
            spacing=list(spacing),
            direction=direction
        )
        
        return img_ants

    except Exception as e:
        print(f"   ⚠️ 内存加载失败: {e}")
        return None

# ============================================================
# 1. 路径与全局配置
# ============================================================
# MRI 处理结果根目录
MRI_ROOT = r"F:\ADNI\PredictionAD\ADNI-MultiPredict\data\processed\MRI_Nii\MRI_Nii"
# PET 原始数据目录
PET_RAW_DIR = r"F:\ADNI\PredictionAD\ADNI-MultiPredict\data\raw\PET_Aβ_Nii"
# PET 处理结果输出目录
PET_OUT_ROOT = r"F:\ADNI\PredictionAD\ADNI-MultiPredict\data\processed\PET_processed"
# 标准空间模板 (必须与 MRI 预处理时一致)
MNI_TEMPLATE = r"F:\ADNI\PredictionAD\ADNI-MultiPredict\src\MNI152_T1_1mm_brain.nii.gz"

os.makedirs(PET_OUT_ROOT, exist_ok=True)


# ============================================================
# 2. 核心辅助函数
# ============================================================
def parse_id_and_date(filename):
    """从文件名提取 Subject ID 和 日期"""
    sid_match = re.search(r"(\d{3}_S_\d{4})", filename)
    date_match = re.search(r"(\d{4}-\d{2}-\d{2})", filename)
    if sid_match and date_match:
        sid = sid_match.group(1)
        date_obj = datetime.strptime(date_match.group(1), "%Y-%m-%d")
        return sid, date_obj
    return None, None

def find_mri_resources(sid, pet_date):
    """在 MRI 根目录下寻找匹配的 MRI (90天内) 及其矩阵"""
    # 遍历所有 MRI 样本文件夹
    mri_folders = [d for d in os.listdir(MRI_ROOT) if os.path.isdir(os.path.join(MRI_ROOT, d))]
    
    for folder in mri_folders:
        m_sid, m_date = parse_id_and_date(folder)
        if m_sid == sid:
            diff_days = abs((pet_date - m_date).days)
            if diff_days <= 90:
                # 构建该 MRI 对应的各文件路径
                sample_path = os.path.join(MRI_ROOT, folder)
                reorient_file = os.path.join(sample_path, f"{folder}_reorient.nii.gz")
                trans_dir = os.path.join(sample_path, "transforms")
                
                # 矩阵定位
                affine = os.path.join(trans_dir, f"{folder}_to_MNI_0GenericAffine.mat")
                warp = os.path.join(trans_dir, f"{folder}_to_MNI_1Warp.nii.gz")
                
                # 检查必要文件是否存在
                if os.path.exists(reorient_file) and os.path.exists(affine) and os.path.exists(warp):
                    return reorient_file, affine, warp, diff_days
    return None, None, None, None

# ============================================================
# 3. 主处理流程
# ============================================================
def main():
    if not os.path.exists(MNI_TEMPLATE):
        print(f"❌ 找不到 MNI 模板: {MNI_TEMPLATE}")
        return

    # 获取所有待处理的 PET 文件
    pet_files = glob.glob(os.path.join(PET_RAW_DIR, "*.nii.gz"))
    print(f"🔍 找到原始 PET 数据: {len(pet_files)} 个")
    
    fixed_template = ants.image_read(MNI_TEMPLATE)
    match_records = []

    for pet_path in pet_files:
        p_filename = os.path.basename(pet_path)
        p_sid, p_date = parse_id_and_date(p_filename)
        
        if not p_sid:
            print(f"⚠️ 无法解析 PET 文件名: {p_filename}")
            continue

        # 匹配 MRI 资源
        m_reorient, m_affine, m_warp, gap = find_mri_resources(p_sid, p_date)
        
        if not m_reorient:
            # print(f"⏳ 样本 {p_sid} 未找到 90 天内匹配且处理完整的 MRI，跳过。")
            continue

        # 检查是否已处理过
        sample_out_name = p_filename.replace(".nii.gz", "")
        sample_out_dir = os.path.join(PET_OUT_ROOT, sample_out_name)
        os.makedirs(sample_out_dir, exist_ok=True)
        final_pet_mni = os.path.join(sample_out_dir, f"{sample_out_name}_mni.nii.gz")

        if os.path.exists(final_pet_mni):
            print(f"⏩ 跳过已存在的样本: {p_sid}")
            continue

        print(f"\n🚀 正在处理配对: {p_sid} | 时间差: {gap} 天")
        print(f"   MRI 参考: {os.path.basename(m_reorient)}")

        try:
            # 1. 读取图像
            moving_pet = load_pet_safely(pet_path)
            if moving_pet is None:
                print(f"   ❌ 无法读取 PET 文件，跳过: {pet_path}")
                continue 
            
            fixed_mri = ants.image_read(m_reorient)

            # 2. PET-to-MRI 刚体配准
            print("   [1/2] 正在执行 PET -> MRI 刚体配准...")
            
            reg = ants.registration(
                fixed=fixed_mri,
                moving=moving_pet,
                type_of_transform='Rigid',
                # --- 建议增加以下两个参数 ---
                initial_transform=None,      # 自动寻找几何中心对齐，防止 PET 和 MRI 初始位置偏差过大
                aff_metric='mattes'          # 跨模态（PET 和 MRI）建议用 mattes 或 gc，互信息法更稳健
            )

            # 3. 复合变换：[Warp, Affine, PET_to_MRI_Rigid]
            # 注意：transformlist 的顺序是从目标空间往原始空间回溯
            print("   [2/2] 正在应用复合变换投射至 MNI 空间...")
            pet_in_mni = ants.apply_transforms(
                fixed=fixed_template,
                moving=moving_pet,
                transformlist=[m_warp, m_affine, reg['fwdtransforms'][0]],
                interpolator='linear'
            )

            # 保存结果
            ants.image_write(pet_in_mni, final_pet_mni)
            print(f"   ✅ 处理成功: {os.path.basename(final_pet_mni)}")
            
            match_records.append({
                "Subject_ID": p_sid,
                "Gap_Days": gap,
                "PET_File": p_filename,
                "MRI_Reference": os.path.basename(m_reorient)
            })

        except Exception as e:
            print(f"   ❌ 处理过程中出错: {e}")

    # 保存匹配报表
    if match_records:
        df = pd.DataFrame(match_records)
        df.to_csv(os.path.join(PET_OUT_ROOT, "pet_mri_match_report.csv"), index=False)
        print(f"\n🎉 所有任务完成！共处理 {len(match_records)} 对数据。报表已生成。")

if __name__ == "__main__":
    main()