import matplotlib.pyplot as plt
import numpy as np

# 1. 设置全局字体与样式，确保论文级高清质感
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Liberation Sans', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 2. 准备数据
categories = ['Overall MAE', '>54m MAE', 'Endpoint MAE', 'Slope MAE']

# 提取骨干网络 (ADAS-only backbone) 的均值与标准差
backbone_means = [4.6687, 4.6903, 6.2266, 2.5356]  # Overall根据ΔMAE反推: 4.4994 - (-0.1693) = 4.6687
backbone_stds = [0.0983, 0.1948, 0.1837, 0.0677]

# 提取我们模型 (HARC_ADAS) 的均值与标准差
harc_means = [4.4994, 4.0275, 5.7717, 2.3956]
harc_stds = [0.0935, 0.2890, 0.1507, 0.0602]

x = np.arange(len(categories))
width = 0.35  # 柱状图宽度

# 3. 创建画布并配置莫兰迪配色
fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300) # 高分辨率输出

morandi_blue = '#8da1b0'   # 对应原图蓝色，换成图二左侧的低饱和度灰蓝
morandi_orange = '#cca088' # 对应原图橙色，换成图二右侧的低饱和度泥卡其

# 4. 绘制柱状图与误差线 (Error Bars)
rects1 = ax.bar(x - width/2, backbone_means, width, yerr=backbone_stds, 
                label='ADAS-only backbone', color=morandi_blue,
                error_kw={'ecolor': 'black', 'capsize': 4, 'elinewidth': 1.2, 'capthick': 1.2})

rects2 = ax.bar(x + width/2, harc_means, width, yerr=harc_stds, 
                label='HARC-ADAS', color=morandi_orange,
                error_kw={'ecolor': 'black', 'capsize': 4, 'elinewidth': 1.2, 'capthick': 1.2})

# 5. 图表文本与美化调整
ax.set_ylabel('MAE', fontsize=12)
ax.set_title('Main predictive performance', fontsize=14, pad=15, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=11, rotation=20, ha='right') # 适当旋转避免重叠

# 设置图例位置与无边框美化
ax.legend(frameon=False, fontsize=11, loc='upper right')

# 隐藏上方和右侧的坐标轴线 (Spines)，对齐图二的简约高级风
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_color('#444444')
ax.spines['bottom'].set_color('#444444')

# 添加淡灰色水平网格线
ax.grid(axis='y', linestyle='-', linewidth=0.5, color='#e5e5e5', zorder=0)
ax.set_axisbelow(True) # 确保网格线在柱状图下方

# 6. 调整布局并导出图像
plt.tight_layout()
plt.savefig('Main_predictive_performance_morandi.jpg', dpi=300, bbox_inches='tight')
plt.show()