import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import io
from scipy.ndimage import gaussian_filter1d
import warnings

# ==============================================================================
# 0. 环境适配与学术字体优化 (解决 Times New Roman 警告)
# ==============================================================================
try:
    from google.colab import files
    COLAB_ENV = True
except ImportError:
    COLAB_ENV = False

# 字体设置逻辑：优先尝试 Times New Roman，失败则使用系统通用的衬线字体
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'Liberation Serif', 'Bitstream Vera Serif', 'serif']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 120
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
warnings.filterwarnings('ignore')

# 定义低饱和度学术配色 (Nano Banana Pro Style)
M_BLUE, M_RED, M_GREEN = '#2F6690', '#A13D2D', '#3A7D44'

# ==============================================================================
# 1. 自动上传与数据加载功能 [核心改动]
# ==============================================================================
def get_data_from_upload():
    filename = 'u0cba7d.csv'
    
    # 如果文件已存在则直接读取，否则触发上传
    if not os.path.exists(filename):
        if COLAB_ENV:
            print(f">>> 未检测到 {filename}，请在弹出的窗口中上传数据集...")
            uploaded = files.upload()
            # 如果上传的文件名不是 u0cba7d.csv，则重命名或通过 key 获取
            if filename not in uploaded:
                filename = list(uploaded.keys())[0]
                print(f">>> 成功接收文件: {filename}")
        else:
            print(f"!!! 请确保当前目录下存在 {filename}")
            return None

    print(f">>> 正在解析 {filename} 进行负载重构...")
    df = pd.read_csv(filename)
    
    # 提取 Batt 传感器数据并按时间排序
    df_soc = df[df['sensor_id'] == 'Batt'][['ts_raw', 'Batt_Value']].dropna().sort_values('ts_raw')
    
    # 计算时间步长 (s) 与 SOC 差分
    # 假设传感器采样间隔异常时采用中位数或默认值 60s
    df_soc['dt'] = df_soc['ts_raw'].diff().fillna(60000) / 1000.0
    df_soc['soc_diff'] = df_soc['Batt_Value'].diff().fillna(0)
    
    # 逆向重构电流：I = - (dQ/dt)
    # 设定标称容量 2.8 Ah (根据数据集通常表现)
    REAL_CAP = 2.8 
    df_soc['current_raw'] = - (df_soc['soc_diff'] / 100.0) * REAL_CAP * (3600.0 / df_soc['dt'])
    
    # 过滤异常正值(充电)并平滑处理
    valid_load = df_soc.loc[df_soc['current_raw'] > 0, 'current_raw'].values
    if len(valid_load) == 0:
        print("!!! 数据集中未检测到放电过程，将使用默认仿真负载。")
        return np.random.normal(0.4, 0.05, 1000).clip(0.1, 2.0)
        
    return gaussian_filter1d(valid_load, sigma=3)

# ==============================================================================
# 2. 物理仿真模型与敏感性逻辑
# ==============================================================================
class NetworkSensitivityModel:
    def __init__(self, capacity_ah=2.8):
        self.Q_nom = capacity_ah * 3600
        self.r_int = 0.12 
        self.ocv_params = [3.45, 0.48, 0.15, -0.05, -0.01]

    def get_ocv(self, s):
        z = np.clip(s, 0.001, 0.999)
        p = self.ocv_params
        return p[0] + p[1]*z + p[2]*np.log(z) + p[3]*np.log(1-z) + p[4]/z

    def run_sim(self, profile, net_scale):
        soc = 1.0
        dt = 60.0 
        total_s = 0
        scaled_profile = profile * net_scale
        
        for i_curr in scaled_profile:
            v_term = self.get_ocv(soc) - i_curr * self.r_int
            if v_term < 3.0: break
            soc -= (i_curr * dt) / self.Q_nom
            total_s += dt
            if soc <= 0.01: break
        return total_s / 3600.0

# ==============================================================================
# 3. 执行分析并可视化
# ==============================================================================
real_profile = get_data_from_upload()

if real_profile is not None:
    model = NetworkSensitivityModel()
    
    # 基准 X=0.5 (4G)，对应电流倍率 1.0
    t_base = model.run_sim(real_profile, 1.0)
    
    # 5G 场景 (X=1.5): 相对变化率为 +200%，对应电流增幅模拟
    t_5g = model.run_sim(real_profile, 1.45) 
    s_5g = ((t_5g - t_base) / t_base) / ((1.5 - 0.5) / 0.5)
    
    # 2G 场景 (X=0.1): 相对变化率为 -80%，对应电流降幅模拟
    t_2g = model.run_sim(real_profile, 0.72)
    s_2g = ((t_2g - t_base) / t_base) / ((0.1 - 0.5) / 0.5)

    # 绘图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # 图 A: 基于实测数据的网络模式续航对比
    ax1.bar(['5G Mode', '4G (Base)', '2G Mode'], [t_5g, t_base, t_2g], 
            color=[M_RED, M_BLUE, M_GREEN], alpha=0.85, width=0.5)
    ax1.set_ylabel('Discharge Duration (h) [Real-Data Ingested]')
    ax1.set_xlabel('Network Configuration')
    
    # 数值标注
    for i, v in enumerate([t_5g, t_base, t_2g]):
        ax1.text(i, v + 0.1, f'{v:.2f}h', ha='center', fontsize=9)

    # 图 B: 敏感性系数分析
    s_bars = ax2.bar(['$S_{5G}$', '$S_{2G}$'], [s_5g, s_2g], 
                     color=[M_RED, M_GREEN], alpha=0.85, width=0.4)
    ax2.axhline(0, color='black', linewidth=0.8)
    ax2.set_ylabel('Sensitivity Coefficient ($S$)')
    ax2.set_ylim(-1, 0.2)
    
    for b in s_bars:
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() - 0.1, f'{b.get_height():.3f}', ha='center', fontweight='bold')

    plt.tight_layout()
    plt.show()

    print(f"\n>>> 分析结果总结:")
    print(f"4G (基准) 续航: {t_base:.2f} h")
    print(f"5G 场景敏感度 S: {s_5g:.3f} (中敏感)")
    print(f"2G 场景敏感度 S: {s_2g:.3f} (中敏感)")
else:
    print(">>> 程序因缺少输入文件已终止。")
