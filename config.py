"""
logBB QSPR 建模 — 全局配置
============================
修改此文件即可适配你的数据，无需改动其他模块。
"""

import os

# ============================================================
# 1. 路径
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "PETBD_v20240912_selected.csv")   # ← 改成你的 CSV 路径
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")

# ============================================================
# 2. 列名映射（按你的 CSV 实际列名修改）
# ============================================================
ID_COL = "compound"               # 化合物标识列，没有的话设 None
SMILES_COL = "SMILES"       # SMILES 列（若数据里没有，留作占位，会自动从 COMPUTE_DESCRIPTORS_SOURCE 算）
LOGBB_COL = "logBB"         # 目标变量
F18_COL = "F18"             # 是否含 18F（1/0），没有的话设 None 并关掉 F18_STRATIFY
F18_DETECT_FROM = "compound"

# ============================================================
# 2.1 描述符自动计算（如果数据里没有描述符列，会自动调用）
# ============================================================
COMPUTE_DESCRIPTORS = True             # 若数据没描述符列，自动用 RDKit/Mordred 计算
COMPUTE_DESCRIPTORS_SOURCE = "compound"  # 从此列算描述符（SMILES 或化合物名）
COMPUTE_DESCRIPTORS_PUBCHEM = False    # compound 不是 SMILES 时，是否用 PubChem 查询（慢，需联网）
DESCRIPTOR_METHOD = "mordred"          # "mordred"(~1800个) / "rdkit"(~200个) / "auto"(优先mordred,失败降级)
DESCRIPTOR_CACHE = os.path.join(OUTPUT_DIR, "data_with_descriptors.csv")  # 缓存路径

# ============================================================
# 3. 数据划分
# ============================================================
TEST_SIZE = 0.15            # 测试集比例
VAL_SIZE = 0.15             # 验证集比例（从剩余训练集里切）
RANDOM_STATE = 42

# 分层策略
F18_STRATIFY = True          # 是否按 18F 分层
LOGBB_STRATIFY = True        # 是否按 logBB 区间分层
LOGBB_BINS = [-float("inf"), -1, 0, float("inf")]   # 低 / 中 / 高
LOGBB_BIN_LABELS = ["low", "medium", "high"]

# ============================================================
# 4. 描述符预筛选（Mordred / 大量描述符场景，先粗筛再精筛）
# ============================================================
#   流程: 常数/低方差 → 高缺失 → 高相关 → 互信息 → SHAP → VIF → 穷举
PREFILTER_ENABLED = True         # 是否启用预筛选（Mordred 必须开）
PREFILTER_VAR_THRESHOLD = 0.01   # 方差阈值（低于此值的丢弃）
PREFILTER_NAN_THRESHOLD = 0.20   # 缺失率阈值（>20% 丢弃）
PREFILTER_CORR_THRESHOLD = 1.0  # 相关系数阈值（=1.0 表示不做高相关去除，
                                 # 避免误删互信息选出的有效特征组合）
PREFILTER_MI_TOP_K = 9999        # 互信息初筛保留数（设很大=不提前砍候选，
                                 # 留给 feature_selection 的 MI 在全量池里精选）

# ============================================================
# 5. 特征选择（精筛）
# ============================================================
SHAP_TOP_K = 30              # SHAP 排序后保留前 K 个（可选，缺则跳过）
MI_TOP_K = 20                # 互信息排序候选数（主选特征生成方式，无需 shap）
VIF_THRESHOLD = 10.0         # VIF 阈值（>10 则认为共线）
MIN_FEATURES = 5             # 最少保留描述符个数
MAX_FEATURES = 10            # 最多保留描述符个数
USE_EXHAUSTIVE_SEARCH = True # True=穷举; False=前向选择（特征多时更快）
EXHAUSTIVE_MAX_CANDIDATES = 18  # VIF 后候选 ≤ 此值才启用穷举

# ============================================================
# 6. 建模 & 验证
# ============================================================
CV_FOLDS = 5                 # 交叉验证折数
NESTED_OUTER_FOLDS = 5       # 嵌套 CV 外层折数
NESTED_INNER_FOLDS = 3       # 嵌套 CV 内层折数

# 对比模型
USE_PLS = True
USE_SVR = True
SVR_C = 10.0
SVR_GAMMA = "scale"

# XGBoost 参数
XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": RANDOM_STATE,
    "verbosity": 0,
}

# ============================================================
# 7. 模型评估
# ============================================================
N_BOOTSTRAP = 200            # Bootstrap 重采样次数
N_Y_RANDOM = 200             # Y-randomization 次数
N_Y_RANDOM_SEEDS = range(0, N_Y_RANDOM)

# 适用域 (Williams plot) 杠杆值阈值
LEVERAGE_THRESHOLD = None    # None = 自动算 3*p/n，手动设如 0.5
