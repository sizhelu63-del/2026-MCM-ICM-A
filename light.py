import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.ndimage import gaussian_filter1d

# ==============================================================================
# 0. Nano Banana Pro 学术风格配置 (Times New Roman & Muted Colors)
# ==============================================================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'serif']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['figure.dpi'] = 150
plt.rcParams['axes.spines.top'], plt.rcParams['axes.spines.right'] = False, False

# 学术配色：低饱和度 (蓝-基准, 红-高亮, 绿-低亮)
M_BLUE, M_RED, M_GREEN = '#2F6690', '#A13D2D', '#3A7D44'

# ==============================================================================
# 1. 数据读取与负载特征还原
# ==============================================================================
def get_load_from_csv(file_name='u0cba7d.csv'):
    if os.path.exists(file_name):
        df = pd.read_csv(file_name)
        df_soc = df[df['sensor_id'] == 'Batt'][['ts_raw', 'Batt_Value']].dropna().sort_values('ts_raw')
        df_soc['dt'] = df_soc['ts_raw'].diff().fillna(60000) / 1000.0
        df_soc['soc_diff'] = df_soc['Batt_Value'].diff().fillna(0)
        # 逆推电流 (Ah=2.8)
        df_soc['current_raw'] = -(df_soc['soc_diff'] / 100.0) * 2.8 * (3600.0 / df_soc['dt'])
        return gaussian_filter1d(df_soc.loc[df_soc['current_raw'] > 0, 'current_raw'].values, sigma=3)
    return np.random.normal(0.45, 0.05, 1000).clip(0.1, 1.5)

real_load = get_load_from_csv()

# ==============================================================================
# 2. 物理仿真模型
# ==============================================================================
class BrightnessModel:
    def __init__(self, cap=2.8):
        self.cap_as = cap * 3600
        self.r_int = 0.12
        self.ocv_params = [3.45, 0.48, 0.15, -0.05, -0.01]

    def get_ocv(self, s):
        z = np.clip(s, 0.001, 0.999)
        p = self.ocv_params
        return p[0] + p[1]*z + p[2]*np.log(z) + p[3]*np.log(1-z) + p[4]/z

    def run(self, profile, bright_scale):
        soc, dt, total_s = 1.0, 60.0, 0
        # 亮度权重直接作用于电流负载 (模拟显示功耗变化)
        for i_curr in profile * bright_scale:
            v = self.get_ocv(soc) - i_curr * self.r_int
            if v < 3.0 or soc <= 0.01: break
            soc -= (i_curr * dt) / self.cap_as
            total_s += dt
        return total_s / 3600.0

# ==============================================================================
# 3. 执行分析 (基准 0.5)
# ==============================================================================
model = BrightnessModel()
# 逻辑映射：归一化亮度 X 与 电流倍率的关系
# 基准 X=0.5 -> Scale=1.0
t_base = model.run(real_load, 1.0)
# 高亮 X=0.8 (dX/X = 0.6) -> 对应负载增加
t_high = model.run(real_load, 1.25) 
s_high = ((t_high - t_base) / t_base) / 0.6
# 低亮 X=0.2 (dX/X = -0.6) -> 对应负载减少
t_low = model.run(real_load, 0.75)
s_low = ((t_low - t_base) / t_base) / -0.6

# ==============================================================================
# 4. 可视化
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

ax1.bar(['High (0.8)', 'Base (0.5)', 'Low (0.2)'], [t_high, t_base, t_low], 
        color=[M_RED, M_BLUE, M_GREEN], alpha=0.8, width=0.5)
ax1.set_ylabel('Discharge Time (h)')
ax1.set_xlabel('Brightness Level')

ax2.bar(['$S_{High}$', '$S_{Low}$'], [s_high, s_low], 
        color=[M_RED, M_GREEN], alpha=0.8, width=0.4)
ax2.axhline(0, color='black', lw=0.8)
ax2.set_ylabel('Sensitivity Coefficient ($S$)')
ax2.set_ylim(-1, 0) # 亮度敏感性通常为负

plt.tight_layout()
plt.show()

print(f"S_High: {s_high:.3f}, S_Low: {s_low:.3f}")
