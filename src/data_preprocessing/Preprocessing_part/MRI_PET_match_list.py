# 以下脚本将执行以下逻辑：
# 正则表达式解析：从 MRI 文件夹名和 PET 文件名中提取 ID 和日期。
# 时间差计算：使用 datetime 模块计算绝对偏差。
# 阈值过滤：仅保留相差 $\pm 90$ 天以内的配对。
# 输出报表：生成 multimodal_match_list.csv。

import os
import re
import glob
import pandas as pd
from datetime import datetime

# ============================================================
# 1. 路径配置
# ============================================================
# MRI 处理后的结果目录 (包含 _norm.nii.gz 的文件夹)
MRI_RESULT_DIR = r"F:\ADNI\PredictionAD\ADNI-MultiPredict\data\result\MRI_Nii_2"
# PET 原始 NIfTI 目录
PET_RAW_DIR = r"F:\ADNI\PredictionAD\ADNI-MultiPredict\data\raw\PET_Aβ_Nii"
# 输出 CSV 路径
OUTPUT_CSV = r"F:\ADNI\PredictionAD\ADNI-MultiPredict\data\multimodal_match_list.csv"

# ============================================================
# 2. 核心解析函数
# ============================================================
def parse_info(name):
    """
    使用正则表达式提取 Subject ID 和 日期
    匹配格式示例: 022_S_4291 和 2016-02-19
    """
    # 匹配 Subject ID (ddd_S_dddd)
    sid_match = re.search(r"(\d{3}_S_\d{4})", name)
    # 匹配日期 (YYYY-MM-DD)
    date_match = re.search(r"(\d{4}-\d{2}-\d{2})", name)
    
    sid = sid_match.group(1) if sid_match else None
    date_str = date_match.group(1) if date_match else None
    
    if sid and date_str:
        try:
            date_obj = datetime.strptime(date_str, "%Y-%m-%d")
            return sid, date_obj
        except ValueError:
            return sid, None
    return None, None

# ============================================================
# 3. 执行匹配逻辑
# ============================================================
def main():
    # A. 扫描所有处理好的 MRI 样本 (取文件夹名)
    mri_folders = [d for d in os.listdir(MRI_RESULT_DIR) if os.path.isdir(os.path.join(MRI_RESULT_DIR, d))]
    print(f"🔍 找到已处理 MRI 文件夹: {len(mri_folders)} 个")

    # B. 扫描所有原始 PET 文件
    pet_files = glob.glob(os.path.join(PET_RAW_DIR, "*.nii.gz"))
    print(f"🔍 找到原始 PET 文件: {len(pet_files)} 个")

    match_results = []

    # C. 嵌套循环匹配 (优化思路：按 SID 分组匹配)
    for m_folder in mri_folders:
        m_sid, m_date = parse_info(m_folder)
        if not m_sid or not m_date: continue

        for p_path in pet_files:
            p_name = os.path.basename(p_path)
            p_sid, p_date = parse_info(p_name)
            
            if not p_sid or not p_date: continue

            # 如果 ID 相同，计算日期差
            if m_sid == p_sid:
                diff_days = abs((m_date - p_date).days)
                
                # 判定是否在 ±90 天以内
                if diff_days <= 90:
                    # 获取 MRI 最终 norm 文件的路径
                    m_norm_path = os.path.join(MRI_RESULT_DIR, m_folder, f"{m_folder}_norm.nii.gz")
                    
                    match_results.append({
                        "Subject_ID": m_sid,
                        "MRI_Date": m_date.strftime("%Y-%m-%d"),
                        "PET_Date": p_date.strftime("%Y-%m-%d"),
                        "Gap_Days": diff_days,
                        "MRI_Norm_Path": m_norm_path,
                        "PET_Raw_Path": p_path
                    })

    # D. 保存结果
    df = pd.DataFrame(match_results)
    if not df.empty:
        # 按 Subject_ID 和日期差排序，保证结果清晰
        df = df.sort_values(by=["Subject_ID", "Gap_Days"])
        df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')
        print(f"\n🎉 匹配完成！共找到 {len(df)} 对多模态样本。")
        print(f"📄 结果已保存至: {OUTPUT_CSV}")
        
        # 打印前 5 条看看
        print("\n部分匹配示例:")
        print(df[["Subject_ID", "Gap_Days", "MRI_Date", "PET_Date"]].head())
    else:
        print("❌ 未发现符合 ±90 天要求的匹配项，请检查文件名格式。")

if __name__ == "__main__":
    main()