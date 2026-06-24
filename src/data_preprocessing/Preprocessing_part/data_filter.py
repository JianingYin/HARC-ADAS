import pandas as pd
import numpy as np

# 1. 加载数据
source_path = r"F:\ADNI\PredictionAD\data_collect\master.xlsx"
target_path = r"F:\ADNI\PredictionAD\data_collect\feature_index_final2.xlsx"

df_source = pd.read_excel(source_path)
df_target = pd.read_excel(target_path)

# 预处理：统一 ID 格式
df_source['CSF_PTID'] = df_source['CSF_PTID'].astype(str)
df_target['ID'] = df_target['ID'].astype(str)

def fill_process(row):
    pid = row['ID']
    # 筛选该患者在源表中的记录
    p_src = df_source[df_source['CSF_PTID'] == pid]
    
    if p_src.empty:
        return row

    # --- 定义 T1, T2, T3 的匹配逻辑 ---
    
    # 辅助函数：根据数值在源表中找对应的 VISCODE2
    def get_viscode(src_df, val, val_col):
        if pd.isna(val): return np.nan
        # 寻找数值匹配的行
        match = src_df[src_df[val_col] == val]
        return match['CSF_VISCODE2'].values[0] if not match.empty else np.nan

    def get_adas_viscode(src_df, val, val_col):
        if pd.isna(val): return np.nan
        match = src_df[src_df[val_col] == val]
        return match['ADAS_VISCODE2'].values[0] if not match.empty else np.nan

    # 填充 CSF 时间点
    row['CSF_VISCODE1'] = get_viscode(p_src, row['T1_CSF_ABETA42'], 'CSF_ABETA42')
    row['CSF_VISCODE2'] = get_viscode(p_src, row['T2_CSF_ABETA42'], 'CSF_ABETA42')
    row['CSF_VISCODE3'] = get_viscode(p_src, row['T3_CSF_ABETA42'], 'CSF_ABETA42')

    # 填充 ADAS 时间点 (重点修复 T3)
    # 根据你提供的样表列名：
    # T1 对应 ADAS_VISCODE1 (在表末尾)
    # T2 对应 ADAS_VISCODE2
    # T3 对应 ADAS_VISCODE3.1 (Pandas 自动重命名后的列名)
    
    row['ADAS_VISCODE1'] = get_adas_viscode(p_src, row['T1_ADAS'], 'ADAS_TOTAL13_0_85score')
    row['ADAS_VISCODE2'] = get_adas_viscode(p_src, row['T2_ADAS'], 'ADAS_TOTAL13_0_85score')
    
    # 兼容处理：检查是否存在 ADAS_VISCODE3.1 这个列名
    t3_col = 'ADAS_VISCODE3.1' if 'ADAS_VISCODE3.1' in row.index else 'ADAS_VISCODE3'
    row[t3_col] = get_adas_viscode(p_src, row['T3_ADAS'], 'ADAS_TOTAL13_0_85score')

    return row

print("正在执行精准匹配填充...")
df_target = df_target.apply(fill_process, axis=1)

# 保存结果
output_path = r"F:\ADNI\PredictionAD\data_collect\feature_index_fixed.xlsx"
df_target.to_excel(output_path, index=False)
print(f"处理完成！请查看新生成的表：{output_path}")