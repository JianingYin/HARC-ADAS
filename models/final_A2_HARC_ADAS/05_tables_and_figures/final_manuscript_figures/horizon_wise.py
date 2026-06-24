import matplotlib.pyplot as plt
import numpy as np

# 1. 设置全局字体与样式，确保论文级高清质感
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Liberation Sans', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 2. 准备数据
horizons = ['12m', '24m', '36m', '48m', '>54m']

# 提取骨干网络 (ADAS-only backbone) 的均值与标准差
backbone_means = [4.1598, 4.6226, 4.4767, 5.8806, 4.6903]
backbone_stds = [0.0327, 0.0457, 0.0586, 0.0850, 0.1948]

# 提取我们模型 (HARC_ADAS) 的均值与标准差
harc_means = [4.1610, 4.5218, 4.2624, 5.6174, 4.0275]
harc_stds = [0.0429, 0.0721, 0.1546, 0.1670, 0.2890]

x = np.arange(len(horizons))

# 3. 创建画布并配置莫兰迪配色
fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300) # 300 DPI 高清输出

morandi_blue = '#8da1b0'   # 对应 Backbone 的低饱和度灰蓝
morandi_orange = '#cca088' # 对应 HARC_ADAS 的低饱和度泥卡其

# 4. 绘制带误差线的折线图 (Errorbar)
# zorder控制图层顺序，marker='o'设置数据点为圆圈，ms设置点大小，lw设置线宽
ax.errorbar(x, backbone_means, yerr=backbone_stds, fmt='-o', color=morandi_blue,
            label='ADAS-only backbone', linewidth=2, markersize=6, elinewidth=1.2,
            capsize=4, capthick=1.2, ecolor=morandi_blue, zorder=3)

ax.errorbar(x, harc_means, yerr=harc_stds, fmt='-o', color=morandi_orange,
            label='HARC-ADAS', linewidth=2, markersize=6, elinewidth=1.2,
            capsize=4, capthick=1.2, ecolor=morandi_orange, zorder=4)

# 5. 图表文本与美化调整
ax.set_xlabel('Prediction horizon', fontsize=12, labelpad=10)
ax.set_ylabel('MAE', fontsize=12)
ax.set_title('Horizon-wise ADAS prediction performance', fontsize=14, pad=15, fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(horizons, fontsize=11)
ax.set_ylim(3.6, 6.2) # 适当微调y轴范围，给下方留出美观的空间

# 设置图例位置与无边框美化
ax.legend(frameon=False, fontsize=11, loc='upper left')

# 隐藏上方和右侧的边框线 (Spines)，切换为简约高级风格
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_color('#444444')
ax.spines['bottom'].set_color('#444444')

# 添加淡灰色水平网格线，增强远期数据点（尤其是抖动明显的48m和>54m）的可读性
ax.grid(axis='y', linestyle='-', linewidth=0.5, color='#e5e5e5', zorder=0)
ax.set_axisbelow(True)

# 6. 调整布局并导出图像
plt.tight_layout()
plt.savefig('Horizon_wise_performance_morandi.jpg', dpi=300, bbox_inches='tight')
plt.show()