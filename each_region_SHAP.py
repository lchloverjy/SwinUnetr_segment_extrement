import os

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, confusion_matrix, roc_curve


import shap

# =========================
# 绘图设置
# =========================
from matplotlib import rcParams

plt.style.use('seaborn-v0_8-whitegrid')
rcParams['font.family'] = 'Arial'
rcParams['font.sans-serif'] = ['SimHei', 'Arial']
rcParams['axes.unicode_minus'] = False


RANDOM_SEED = 618
N_BOOT = 1000  # Bootstrap 次数（计算 95%CI）
target_col = '电复律'
regions = ['LA', 'LAA', 'LV', 'PV', 'RA', 'RV']


SHAP_OUTPUT_DIR = r"E:\桌面\结果\python"


os.makedirs(SHAP_OUTPUT_DIR, exist_ok=True)

SELECTED_SUFFIXES = [
    "original_shape_SurfaceArea",
    "original_glszm_LargeAreaLowGrayLevelEmphasis",
    "original_gldm_DependenceEntropy",
    "original_glcm_Id",
    "original_glrlm_RunLengthNonUniformityNormalized",
    "original_gldm_DependenceNonUniformityNormalized",
    "original_glszm_LargeAreaEmphasis",
    "original_glszm_SmallAreaEmphasis",
    "original_shape_Sphericity",
    "original_glszm_ZonePercentage",
    "original_shape_MinorAxisLength",
    "original_glcm_Idm",
    "original_gldm_LowGrayLevelEmphasis",
    "original_glrlm_RunVariance",
    "original_glrlm_ShortRunLowGrayLevelEmphasis",
    "original_shape_LeastAxisLength",
    "original_glrlm_LongRunEmphasis",
    "original_glcm_DifferenceAverage",
    "original_glcm_Idn",
    "original_gldm_LargeDependenceLowGrayLevelEmphasis",
    "original_glcm_MCC",
    "original_gldm_DependenceNonUniformity",
    "original_glrlm_ShortRunEmphasis",
    "original_glszm_ZoneVariance",
    "original_glrlm_RunEntropy",
    "original_shape_Maximum2DDiameterColumn",
    "original_glcm_Correlation",
    "original_glcm_DifferenceEntropy",
    "original_glszm_SizeZoneNonUniformityNormalized",
    "original_glrlm_RunPercentage",
    "original_shape_MajorAxisLength",
    "original_gldm_LargeDependenceEmphasis",
    "original_glcm_Imc1",
    "original_shape_Maximum2DDiameterSlice",
    "original_glszm_SizeZoneNonUniformity",
    "original_firstorder_Median",
    "original_glrlm_LowGrayLevelRunEmphasis",
    "original_gldm_SmallDependenceEmphasis",
    "original_shape_Maximum3DDiameter"
]


def load_data(file_path: str) -> pd.DataFrame:
    print(f"正在读取数据: {file_path}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ 找不到文件: {file_path}")

    try:
        if file_path.lower().endswith(('.xlsx', '.xls')):
            df = pd.read_excel(file_path)
        else:
            try:
                df = pd.read_csv(file_path, encoding='utf-8')
            except UnicodeDecodeError:
                df = pd.read_csv(file_path, encoding='gbk')
    except Exception as e:
        raise ValueError(f"读取文件失败: {e}")

    if target_col not in df.columns:
        raise ValueError(f"❌ 数据中找不到结局变量列: '{target_col}'")

    return df


def to_binary_y(y: pd.Series) -> pd.Series:

    if np.issubdtype(y.dtype, np.number):
        vals = set(pd.unique(y))
        if vals <= {0, 1}:
            return y.astype(int)
        uniq = sorted(list(vals))
        if len(uniq) == 2:
            mp = {uniq[0]: 0, uniq[1]: 1}
            return y.map(mp).astype(int)

    y_str = y.astype(str).str.strip()
    uniq = set(pd.unique(y_str))

    mapping_candidates = [
        ({"0", "1"}, {"0": 0, "1": 1}),
        ({"No", "Yes"}, {"No": 0, "Yes": 1}),
        ({"否", "是"}, {"否": 0, "是": 1}),
        ({"false", "true"}, {"false": 0, "true": 1}),
        ({"False", "True"}, {"False": 0, "True": 1}),
    ]
    for keys, mp in mapping_candidates:
        if uniq <= keys:
            return y_str.map(mp).astype(int)

    le = LabelEncoder()
    y_bin = le.fit_transform(y_str)
    if len(set(y_bin)) != 2:
        raise ValueError(f"❌ 结局变量不是二分类，当前类别={sorted(list(uniq))}")
    return pd.Series(y_bin, index=y.index).astype(int)


def ci95_bootstrap(values: list) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return float(lo), float(hi)


def fmt_ci(point: float, lo: float, hi: float) -> str:
    return f"{point:.3f} ({lo:.3f}-{hi:.3f})"



def perform_shap_analysis(model, X_train_sc, X_test_sc, feature_names, region, shap_output_dir):
    n_background = min(100, X_train_sc.shape[0])
    background_data = shap.sample(X_train_sc, n_background, random_state=RANDOM_SEED)

  
    explainer = shap.KernelExplainer(model.predict, background_data)

   
    n_test_samples = min(200, X_test_sc.shape[0])
    X_test_sample = shap.sample(X_test_sc, n_test_samples, random_state=RANDOM_SEED)

    shap_values = explainer.shap_values(X_test_sample)

  
    plt.figure(figsize=(12, 8))

 
    if isinstance(shap_values, list):
        shap_values_array = shap_values[1]  # 对于二分类，通常取索引1
    else:
        shap_values_array = shap_values

    
    shap.summary_plot(
        shap_values_array,
        X_test_sample,
        feature_names=feature_names,
        show=False,
        plot_size=(12, 8),
        max_display=20  # 最多显示20个特征
    )


    plt.title(f'SHAP Summary Plot for {region} Region', fontsize=16, fontweight='bold')
    plt.tight_layout()


    shap_filename = os.path.join(shap_output_dir, f"SHAP_蜂巢图_{region}.png")
    plt.savefig(shap_filename, dpi=1200, bbox_inches='tight')
    plt.close()




    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values_array,
        X_test_sample,
        feature_names=feature_names,
        plot_type="bar",
        show=False,
        max_display=15
    )

    plt.title(f'SHAP Feature Importance for {region} Region', fontsize=16, fontweight='bold')
    plt.tight_layout()

    bar_filename = os.path.join(shap_output_dir, f"SHAP_特征重要性_{region}.png")
    plt.savefig(bar_filename, dpi=1200, bbox_inches='tight')
    plt.close()



    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'mean_abs_shap': np.abs(shap_values_array).mean(axis=0)
    }).sort_values('mean_abs_shap', ascending=False)

    importance_filename = os.path.join(shap_output_dir, f"SHAP_特征重要性_{region}.csv")
    feature_importance.to_csv(importance_filename, index=False, encoding='utf-8-sig')



    return feature_importance


def analyze_regions_svm(df: pd.DataFrame, output_dir: str):
    rng = np.random.RandomState(RANDOM_SEED)
    results = []


    shap_output_dir = SHAP_OUTPUT_DIR
    os.makedirs(shap_output_dir, exist_ok=True)
    print(f"\nSHAP结果将保存至: {shap_output_dir}")

    y_all_raw = df[target_col]
    df_train, df_test = train_test_split(
        df, test_size=0.3, random_state=RANDOM_SEED, stratify=y_all_raw
    )


    y_train = to_binary_y(df_train[target_col])
    y_test = to_binary_y(df_test[target_col])

    print(f"\n数据集划分完成 (随机种子={RANDOM_SEED}):")
    print(f"  训练集样本数: {len(df_train)}")
    print(f"  测试集样本数: {len(df_test)}")
    print("-" * 60)


    plt.figure(figsize=(10, 8), dpi=1200)
    colors = ['#E63946', '#457B9D', '#1D3557', '#2A9D8F', '#E9C46A', '#F4A261']

    for idx, region in enumerate(regions):
        print(f"\n正在分析区域: {region} ...")

        target_cols = [f"{region}_{suffix}" for suffix in SELECTED_SUFFIXES]
        region_cols = [c for c in target_cols if c in df.columns]

        if len(region_cols) == 0:
            print(f"  ⚠️ 警告: 未找到区域 {region} 的指定特征，跳过。")
            continue

        print(f"  -> 使用特征数: {len(region_cols)}")

        X_train = df_train[region_cols]
        X_test = df_test[region_cols]


        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc = scaler.transform(X_test)

        svm_model = SVC(kernel='rbf', probability=True, random_state=RANDOM_SEED)
        svm_model.fit(X_train_sc, y_train)


        y_pred = svm_model.predict(X_test_sc).astype(int)
        y_prob = svm_model.predict_proba(X_test_sc)[:, 1]


        auc_val = roc_auc_score(y_test, y_prob)
        acc_val = accuracy_score(y_test, y_pred)
        f1_val = f1_score(y_test, y_pred)

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
        sens_val = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec_val = tn / (tn + fp) if (tn + fp) > 0 else 0

        n = len(y_test)
        y_test_np = np.asarray(y_test)
        y_pred_np = np.asarray(y_pred)
        y_prob_np = np.asarray(y_prob)

        auc_bs, acc_bs, f1_bs, sens_bs, spec_bs = [], [], [], [], []

        for _ in range(N_BOOT):
            ids = rng.randint(0, n, n)
            if len(np.unique(y_test_np[ids])) < 2:
                continue

            yt = y_test_np[ids]
            yp = y_pred_np[ids]
            ys = y_prob_np[ids]

            auc_bs.append(roc_auc_score(yt, ys))
            acc_bs.append(accuracy_score(yt, yp))
            f1_bs.append(f1_score(yt, yp))

            tn_b, fp_b, fn_b, tp_b = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
            sens_bs.append(tp_b / (tp_b + fn_b) if (tp_b + fn_b) > 0 else 0)
            spec_bs.append(tn_b / (tn_b + fp_b) if (tn_b + fp_b) > 0 else 0)

        auc_lo, auc_hi = ci95_bootstrap(auc_bs)
        acc_lo, acc_hi = ci95_bootstrap(acc_bs)
        f1_lo, f1_hi = ci95_bootstrap(f1_bs)
        sens_lo, sens_hi = ci95_bootstrap(sens_bs)
        spec_lo, spec_hi = ci95_bootstrap(spec_bs)

        print(f"  -> AUC: {auc_val:.4f} (95%CI {auc_lo:.4f}-{auc_hi:.4f}), ACC: {acc_val:.4f}")

        results.append({
            "Region": region,
            "Feature_Count": len(region_cols),
            "AUC (95% CI)": fmt_ci(auc_val, auc_lo, auc_hi),
            "Accuracy (95% CI)": fmt_ci(acc_val, acc_lo, acc_hi),
            "F1 Score (95% CI)": fmt_ci(f1_val, f1_lo, f1_hi),
            "Sensitivity (95% CI)": fmt_ci(sens_val, sens_lo, sens_hi),
            "Specificity (95% CI)": fmt_ci(spec_val, spec_lo, spec_hi),
            "_auc_sort": auc_val
        })

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(
            fpr, tpr, lw=2, color=colors[idx % len(colors)],
            label=f"{region} AUC={auc_val:.3f} (95%CI {auc_lo:.3f}-{auc_hi:.3f})"
        )

        try:
            feature_importance = perform_shap_analysis(
                svm_model,
                X_train_sc,
                X_test_sc,
                region_cols,
                region,
                shap_output_dir
            )


            print(f"  -> 前5个重要特征 (SHAP):")
            for i, (_, row) in enumerate(feature_importance.head(5).iterrows()):
                print(f"      {i + 1}. {row['feature']}: {row['mean_abs_shap']:.4f}")

        except Exception as e:
            print(f"  ⚠️ SHAP分析失败: {e}")
            print("    确保已安装shap库: pip install shap")


    if len(results) == 0:
        print("❌ 没有任何区域产生有效结果（可能列名不匹配或特征缺失）。")
        return

    results_df = pd.DataFrame(results).sort_values(by="_auc_sort", ascending=False).drop(columns=["_auc_sort"])

    perf_csv = os.path.join(output_dir, "SVM_Regional_Performance_95CI.csv")
    results_df.to_csv(perf_csv, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 50)
    print("各区域 SVM 模型性能汇总 (测试集, 含95%CI)")
    print("=" * 50)
    print(results_df.to_string(index=False))
    print(f"\n95%CI 性能表已保存至: {perf_csv}")

    plt.plot([0, 1], [0, 1], 'k--', lw=2, color='grey')
    plt.xlim([-0.02, 1.0])
    plt.ylim([0.0, 1.02])
    plt.xlabel('1 - Specificity', fontsize=12)
    plt.ylabel('Sensitivity', fontsize=12)
    plt.title('ROC Curves of SVM Models by Heart Region', fontsize=15, fontweight='bold')
    plt.legend(loc="lower right", fontsize=9, frameon=True)
    plt.grid(True, linestyle='--', alpha=0.5)

    roc_png = os.path.join(output_dir, "SVM_Regional_ROC_with95CI.png")
    plt.savefig(roc_png, dpi=1200, bbox_inches="tight")
    print(f"ROC 曲线图（图例含95%CI）已保存至: {roc_png}")
    plt.show()



if __name__ == "__main__":

    base_dir = r"C:\Users\HP\PycharmProjects\data_process\select_feature"
    file_name = "一附院影像特征_结局.xlsx"
    file_path = os.path.join(base_dir, file_name)

    if not os.path.exists(file_path):
        if os.path.exists(file_name):
            file_path = file_name
        else:
            print(f"❌ 错误: 找不到文件 {file_path}")
            raise SystemExit(1)

    output_dir = os.path.dirname(file_path) if os.path.dirname(file_path) else "."
    os.makedirs(output_dir, exist_ok=True)

    try:
        df_data = load_data(file_path)
        analyze_regions_svm(df_data, output_dir)
    except Exception as e:
        print(f"\n❌ 程序运行出错: {e}")
        raise