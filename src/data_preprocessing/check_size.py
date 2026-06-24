import pandas as pd

# =========================
# 1. 读取数据
# =========================
csf_path = r"F:\ADNI\PredictionAD\data_collect\for_MRI_VISCODE.xlsx"
mri_path = r"F:\ADNI\PredictionAD\data_collect\PET_file_index_with_Group_60days.xlsx"

csf_df = pd.read_excel(csf_path)
mri_df = pd.read_excel(mri_path)

# =========================
# 2. 统一列名 & 日期格式
# =========================
csf_df.columns = csf_df.columns.str.strip()
mri_df.columns = mri_df.columns.str.strip()

csf_df['CSF_VISDATE'] = pd.to_datetime(csf_df['CSF_VISDATE'])
mri_df['PET_VISDATE'] = pd.to_datetime(mri_df['PET_VISDATE'])

# =========================
# 3. 确保ID一致（关键）
# =========================
csf_df = csf_df.rename(columns={'CSF_PTID': 'PTID'})
mri_df = mri_df.rename(columns={'PET_PTID': 'PTID'})

# =========================
# 4. 按患者做时间匹配
# =========================
results = []

for pid in mri_df['PTID'].unique():

    csf_sub = csf_df[csf_df['PTID'] == pid].copy()
    mri_sub = mri_df[mri_df['PTID'] == pid].copy()

    if len(csf_sub) == 0:
        continue

    for _, mri_row in mri_sub.iterrows():

        mri_date = mri_row['PET_VISDATE']

        # 计算时间差
        csf_sub['diff'] = (csf_sub['CSF_VISDATE'] - mri_date).abs()

        # 找最近的
        best = csf_sub.loc[csf_sub['diff'].idxmin()]

        results.append({
            'PET_PTID': pid,
            'PET_VISDATE': mri_date,
            'PET_VISCODE': best['CSF_VISCODE2'],
            'Matched_CSF_DATE': best['CSF_VISDATE'],
            'Time_Diff_Days': best['diff'].days
        })

# =========================
# 5. 转DataFrame
# =========================
result_df = pd.DataFrame(results)

# =========================
# 6. 合并回原MRI表
# =========================
final_df = mri_df.merge(
    result_df[['PET_PTID', 'PET_VISDATE', 'PET_VISCODE']],
    left_on=['PTID', 'PET_VISDATE'],
    right_on=['PET_PTID', 'PET_VISDATE'],
    how='left'
)

# =========================
# 7. 保存结果
# =========================
output_path = r"F:\ADNI\PredictionAD\data_collect\PET_AB_with_VISCODE_matched.xlsx"
final_df.to_excel(output_path, index=False)

print("✅ PET VISCODE 映射完成")
print("📁 输出文件:", output_path)