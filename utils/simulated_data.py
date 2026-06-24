import pandas as pd
import numpy as np

# 1. 读取原始主表
df = pd.read_excel(r"F:\ADNI\PredictionAD\data_collect\AD_multimodal_master_table_v2.xlsx")

def generate_embeddings(df, column_name, dim):
    """
    根据模态存在标识生成模拟 Embedding
    column_name: 模态标识列名 (如 'MRI')
    dim: Embedding 维度
    """
    # 仅在标识为 1 时生成正态分布的随机数，否则为全 0
    embeddings = []
    for val in df[column_name]:
        if val == 1:
            # 模拟特征向量 (保持在 -1 到 1 之间)
            vec = np.random.normal(0, 0.5, dim).tolist()
        else:
            vec = [0.0] * dim
        embeddings.append(vec)
    return embeddings

# 2. 生成各模态 Embedding
print("正在生成 MRI Embedding (128-dim)...")
df['mri_embedding'] = generate_embeddings(df, 'MRI', 128)

print("正在生成 FDG-PET Embedding (64-dim)...")
df['fdg_embedding'] = generate_embeddings(df, 'PET_FDG', 64)

print("正在生成 Aβ-PET Embedding (64-dim)...")
df['abeta_embedding'] = generate_embeddings(df, 'PET_Aβ', 64)

# 3. 保存为新文件，方便直接输入模型
# 注意：在实际模型输入时，你可能需要将字符串形式的 list 转换回 tensor/array
df.to_csv('AD_multimodal_full_data_with_embeddings.csv', index=False)
print("处理完成！生成文件：AD_multimodal_full_data_with_embeddings.csv")