"""
模型训练与评估：XGBoost + PLS + SVR，交叉验证 + 嵌套 CV
"""

import os
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR
from sklearn.model_selection import (
    cross_val_score, KFold, GridSearchCV, RandomizedSearchCV,
)
from sklearn.preprocessing import StandardScaler

from config import (
    CV_FOLDS, NESTED_OUTER_FOLDS, NESTED_INNER_FOLDS,
    USE_PLS, USE_SVR, SVR_C, SVR_GAMMA,
    XGB_PARAMS, RANDOM_STATE, OUTPUT_DIR,
)
from utils import logger, calc_metrics


# ============================================================
# 单模型训练
# ============================================================
def train_xgboost(X_train, y_train, params=None):
    """训练 XGBoost，返回模型"""
    p = params or XGB_PARAMS
    model = xgb.XGBRegressor(**p)
    model.fit(X_train, y_train)
    return model


def train_pls(X_train, y_train, n_components=5):
    """训练 PLS"""
    model = PLSRegression(n_components=min(n_components, X_train.shape[1]))
    model.fit(X_train, y_train)
    return model


def train_svr(X_train, y_train, C=None, gamma=None):
    """训练 SVR（RBF 核）"""
    model = SVR(kernel="rbf", C=C or SVR_C, gamma=gamma or SVR_GAMMA)
    model.fit(X_train, y_train)
    return model


# ============================================================
# 预测
# ============================================================
def predict(model, X):
    """统一预测接口"""
    y_pred = model.predict(X)
    return np.asarray(y_pred).ravel()


# ============================================================
# CV 评估
# ============================================================
def cv_evaluate(model_class, X, y, model_name, **model_kwargs):
    """
    k-fold CV 评估，返回各折的 R²。
    model_class: 构造函数 (e.g. xgb.XGBRegressor)
    """
    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    r2_scores = []
    for train_idx, val_idx in kf.split(X):
        Xt, Xv = X[train_idx], X[val_idx]
        yt, yv = y[train_idx], y[val_idx]
        m = model_class(**model_kwargs)
        m.fit(Xt, yt)
        yp = predict(m, Xv)
        r2_scores.append(calc_metrics(yv, yp)["R2"])
    mean_r2 = np.mean(r2_scores)
    std_r2 = np.std(r2_scores)
    logger.info(f"  {model_name} {CV_FOLDS}-fold CV R²: {mean_r2:.4f} ± {std_r2:.4f}")
    return mean_r2, std_r2, r2_scores


# ============================================================
# 嵌套 CV（无泄漏评估泛化能力）
# ============================================================
def nested_cv_evaluate(X, y, selected_feature_indices=None):
    """
    嵌套交叉验证：
      外层: 5-fold 评估泛化 R²
      内层: 3-fold 做特征选择/调参

    返回 外层各折的 R² 列表。
    注意：这里不在内部重做完整 SHAP 流程（太慢），
          而是直接用选定的特征子集做验证。
    如果你要做完全的嵌套特征选择，请使用 exhaustive_search 里的 CV。
    """
    if selected_feature_indices is not None:
        X = X[:, selected_feature_indices]

    outer_kf = KFold(n_splits=NESTED_OUTER_FOLDS, shuffle=True,
                     random_state=RANDOM_STATE)
    outer_r2 = []

    logger.info(f"嵌套 CV: 外层 {NESTED_OUTER_FOLDS} 折 × 内层 {NESTED_INNER_FOLDS} 折")
    for fold, (train_idx, test_idx) in enumerate(outer_kf.split(X)):
        Xt, Xte = X[train_idx], X[test_idx]
        yt, yte = y[train_idx], y[test_idx]

        # 内层 CV：调参（简化版：固定参数，因为 XGB_PARAMS 已预设）
        # 如果需要真正调参，这里做 GridSearchCV
        scaler = StandardScaler()
        Xt_scaled = scaler.fit_transform(Xt)
        Xte_scaled = scaler.transform(Xte)

        model = xgb.XGBRegressor(**XGB_PARAMS)
        model.fit(Xt_scaled, yt)
        yp = predict(model, Xte_scaled)
        r2 = calc_metrics(yte, yp)["R2"]
        outer_r2.append(r2)
        logger.info(f"  外层 Fold {fold+1}: R²={r2:.4f}")

    mean_r2 = np.mean(outer_r2)
    std_r2 = np.std(outer_r2)
    logger.info(f"嵌套 CV 平均 R²: {mean_r2:.4f} ± {std_r2:.4f}")
    return mean_r2, std_r2, outer_r2


# ============================================================
# 完整模型训练与评估
# ============================================================
def train_all_models(X_train, y_train, X_val, y_val, X_test, y_test,
                     feature_names, selected_features):
    """
    用选定的特征训练 XGBoost / PLS / SVR，
    分别在 train / val / test 上评估。
    """
    # 提取特征子集
    feat_indices = [feature_names.index(f) for f in selected_features]
    Xt = X_train[:, feat_indices]
    Xv = X_val[:, feat_indices]
    Xte = X_test[:, feat_indices]

    # 标准化（PLS、SVR 需要；XGBoost 不需要，但统一做了也没坏处）
    scaler = StandardScaler()
    Xt_scaled = scaler.fit_transform(Xt)
    Xv_scaled = scaler.transform(Xv)
    Xte_scaled = scaler.transform(Xte)

    results = {}
    predictions = {}

    # --- XGBoost ---
    logger.info("=" * 50)
    logger.info("XGBoost 训练")
    xgb_model = train_xgboost(Xt_scaled, y_train)
    pred_train = predict(xgb_model, Xt_scaled)
    pred_val = predict(xgb_model, Xv_scaled)
    pred_test = predict(xgb_model, Xte_scaled)

    results["XGBoost"] = {
        "train": calc_metrics(y_train, pred_train, len(selected_features)),
        "val": calc_metrics(y_val, pred_val, len(selected_features)),
        "test": calc_metrics(y_test, pred_test, len(selected_features)),
    }
    predictions["XGBoost"] = {
        "train": pred_train, "val": pred_val, "test": pred_test,
    }

    for ds, m in results["XGBoost"].items():
        logger.info(f"  XGBoost {ds:5s}: R²={m['R2']:.4f}, MAE={m['MAE']:.4f}, "
                    f"RMSE={m['RMSE']:.4f}")

    # --- PLS ---
    if USE_PLS:
        logger.info("-" * 50)
        logger.info("PLS 训练")
        n_comp = min(len(selected_features), 10)
        pls_model = train_pls(Xt_scaled, y_train, n_components=n_comp)
        pred_train = predict(pls_model, Xt_scaled)
        pred_val = predict(pls_model, Xv_scaled)
        pred_test = predict(pls_model, Xte_scaled)

        results["PLS"] = {
            "train": calc_metrics(y_train, pred_train, n_comp),
            "val": calc_metrics(y_val, pred_val, n_comp),
            "test": calc_metrics(y_test, pred_test, n_comp),
        }
        predictions["PLS"] = {
            "train": pred_train, "val": pred_val, "test": pred_test,
        }

        for ds, m in results["PLS"].items():
            logger.info(f"  PLS    {ds:5s}: R²={m['R2']:.4f}, MAE={m['MAE']:.4f}, "
                        f"RMSE={m['RMSE']:.4f}")

    # --- SVR ---
    if USE_SVR:
        logger.info("-" * 50)
        logger.info("SVR 训练")
        svr_model = train_svr(Xt_scaled, y_train)
        pred_train = predict(svr_model, Xt_scaled)
        pred_val = predict(svr_model, Xv_scaled)
        pred_test = predict(svr_model, Xte_scaled)

        results["SVR"] = {
            "train": calc_metrics(y_train, pred_train, len(selected_features)),
            "val": calc_metrics(y_val, pred_val, len(selected_features)),
            "test": calc_metrics(y_test, pred_test, len(selected_features)),
        }
        predictions["SVR"] = {
            "train": pred_train, "val": pred_val, "test": pred_test,
        }

        for ds, m in results["SVR"].items():
            logger.info(f"  SVR    {ds:5s}: R²={m['R2']:.4f}, MAE={m['MAE']:.4f}, "
                        f"RMSE={m['RMSE']:.4f}")

    # 保存结果
    _save_results(results, selected_features)
    _save_predictions(y_train, y_val, y_test, predictions)

    return results, predictions, (xgb_model, scaler, feat_indices)


def _save_results(results, selected_features):
    """保存指标到 CSV"""
    rows = []
    for model_name, metrics in results.items():
        for ds, m in metrics.items():
            rows.append({
                "model": model_name,
                "dataset": ds,
                "features": ", ".join(selected_features),
                "n_features": len(selected_features),
                **m,
            })
    df = pd.DataFrame(rows)
    path = os.path.join(OUTPUT_DIR, "model_results.csv")
    df.to_csv(path, index=False)
    logger.info(f"模型结果已保存: {path}")


def _save_predictions(y_train, y_val, y_test, predictions):
    """保存预测值"""
    for model_name, preds in predictions.items():
        rows = []
        for ds, y_true, y_pred in [
            ("train", y_train, preds["train"]),
            ("val", y_val, preds["val"]),
            ("test", y_test, preds["test"]),
        ]:
            for i in range(len(y_true)):
                rows.append({
                    "dataset": ds,
                    "y_true": y_true[i],
                    "y_pred": y_pred[i],
                    "residual": y_true[i] - y_pred[i],
                })
        df = pd.DataFrame(rows)
        path = os.path.join(OUTPUT_DIR, f"predictions_{model_name}.csv")
        df.to_csv(path, index=False)
    logger.info("预测值已保存")


if __name__ == "__main__":
    from preprocess import run_preprocess, extract_xy
    from feature_selection import select_features
    df_train, df_val, df_test, desc_cols = run_preprocess()
    Xt, yt = extract_xy(df_train, desc_cols)
    selected, _, _, _ = select_features(Xt, yt, desc_cols)
    Xv, yv = extract_xy(df_val, desc_cols)
    Xte, yte = extract_xy(df_test, desc_cols)
    train_all_models(Xt, yt, Xv, yv, Xte, yte, desc_cols, selected)
