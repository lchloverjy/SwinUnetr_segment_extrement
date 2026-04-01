import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings
import random  
from scipy import stats

import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn import preprocessing
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, confusion_matrix
from sklearn.base import clone

from scipy.interpolate import make_interp_spline

warnings.filterwarnings('ignore')

from matplotlib import rcParams

plt.style.use('seaborn-v0_8-whitegrid')


rcParams['font.family'] = 'Arial'


rcParams['font.sans-serif'] = ['SimHei', 'Arial']

rcParams['axes.unicode_minus'] = False

RANDOM_SEED = 618


def set_global_seed(seed):
     random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


set_global_seed(RANDOM_SEED)

def format_ci(data, confidence=0.95):
   
    a = 1.0 * np.array(data)
    n = len(a)
    if n <= 1: return f"{np.mean(a):.3f} (N/A)", np.mean(a)
    m, se = np.mean(a), stats.sem(a)
    h = se * stats.t.ppf((1 + confidence) / 2., n - 1)
    return f"{m:.3f} ({m - h:.3f}-{m + h:.3f})", m

def get_feature_suffix(feature_name):
    if "_" in feature_name:
        return feature_name.split("_", 1)[1]
    return feature_name

def get_auc_score_vector(model, X):
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        proba = np.asarray(proba)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1]
        return proba.ravel()

    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X)).ravel()
        mn, mx = np.min(scores), np.max(scores)
        if mx == mn:
            return np.zeros_like(scores)
        return (scores - mn) / (mx - mn)

    return np.asarray(model.predict(X)).ravel()

def make_xgb_classifier(random_seed):
    
    base_params = dict(
        n_estimators=100,
        random_state=random_seed,
        n_jobs=-1
    )
    try:
        return xgb.XGBClassifier(**base_params, use_label_encoder=False, eval_metric='logloss')
    except TypeError:
        pass
    try:
        return xgb.XGBClassifier(**base_params, eval_metric='logloss')
    except TypeError:
        pass
    return xgb.XGBClassifier(**base_params)

def find_optimal_common_features_multi_models(file_path, verbose_errors=True):

    set_global_seed(RANDOM_SEED)

    print(f"正在读取数据: {file_path}")


    try:
        if file_path.endswith('.xlsx') or file_path.endswith('.xls'):
            df = pd.read_excel(file_path)
        else:
            try:
                df = pd.read_csv(file_path, encoding='utf-8')
            except UnicodeDecodeError:
                df = pd.read_csv(file_path, encoding='gbk')
    except Exception as e:
        print(f"读取失败: {e}")
        return


    if '电复律' not in df.columns:
        print("错误：找不到 '电复律' 列")
        return

    y = df['电复律'].copy()


    if not np.issubdtype(y.dtype, np.number):
        le = preprocessing.LabelEncoder()
        y = pd.Series(le.fit_transform(y.astype(str)), index=y.index)


    uniq = pd.unique(y)
    if len(uniq) != 2:
        print(f"错误：目标变量不是二分类（发现类别数={len(uniq)}）")
        return

    exclude_cols = ['电复律', 'patient_sn', 'ID', '住院号', 'filename']
    feature_cols = [c for c in df.columns if c not in exclude_cols and np.issubdtype(df[c].dtype, np.number)]
    X = df[feature_cols]

  
    scaler = preprocessing.StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)


    regions = ['LA', 'LAA', 'LV', 'PV', 'RA', 'RV']
    region_col_map = {}
    for r in regions:
        r_cols = [c for c in X_scaled.columns if c.startswith(f"{r}_")]
        if r_cols:
            region_col_map[r] = r_cols

    if len(region_col_map) < 6:
        print(f"错误：区域列不足6个")
        return


    models_dict = {
        'XGBoost': make_xgb_classifier(RANDOM_SEED),
        'SVM': SVC(probability=True, kernel='rbf', random_state=RANDOM_SEED),
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED),
        'LogisticRegression': LogisticRegression(max_iter=2000, random_state=RANDOM_SEED),
        'KNN': KNeighborsClassifier(n_neighbors=5),  # KNN通常是确定性的，除非用特定solver
        'NaiveBayes': GaussianNB()  # 朴素贝叶斯没有随机性参数
    }


    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)


    axis_k_values = []  
    axis_common_counts = [] 
    model_results = {name: [] for name in models_dict.keys()}

    global_best_auc = -np.inf
    global_best_info = {}

    k_range = range(50, 110, 5)

    for k in k_range:
        current_suffixes_list = []


        for r, cols in region_col_map.items():
            X_region = X_scaled[cols]
            actual_k = min(k, len(cols))
           
            selector = SelectKBest(f_classif, k=actual_k)
            selector.fit(X_region, y)
            selected_cols = X_region.columns[selector.get_support()]
            suffixes = set([get_feature_suffix(col) for col in selected_cols])
            current_suffixes_list.append(suffixes)

  
        common_features = set.intersection(*current_suffixes_list)
        num_common = len(common_features)

        
        common_features = sorted(list(common_features))

        axis_k_values.append(k)
        axis_common_counts.append(num_common)

        if num_common == 0:
            for name in models_dict.keys():
                model_results[name].append(np.nan)
            continue

     
        fusion_cols = []
        for suffix in common_features:
            for r in region_col_map.keys():
                col_name = f"{r}_{suffix}"
                if col_name in X_scaled.columns:
                    fusion_cols.append(col_name)

        if len(fusion_cols) == 0:
            for name in models_dict.keys():
                model_results[name].append(np.nan)
            continue

        X_fusion = X_scaled[fusion_cols]

        print(f"Top-{k} | 共同特征数: {num_common}", end=" | ")

 
        for name, model in models_dict.items():
            scores = []
            try:

                for train_idx, val_idx in cv.split(X_fusion, y):
                    m = clone(model)
                    m.fit(X_fusion.iloc[train_idx], y.iloc[train_idx])
                    y_score = get_auc_score_vector(m, X_fusion.iloc[val_idx])
                    scores.append(roc_auc_score(y.iloc[val_idx], y_score))

                mean_auc = float(np.mean(scores))
                model_results[name].append(mean_auc)

                if mean_auc > global_best_auc:
                    global_best_auc = mean_auc
                    global_best_info = {
                        'model': name,
                        'k': k,
                        'common_count': num_common,
                        'features': common_features
                    }
            except Exception as e:
                model_results[name].append(np.nan)
                if verbose_errors:
                    print(f"[{name}异常]", end=" ")

        xgb_auc = model_results['XGBoost'][-1]
        print(f"AUC(XGB): {xgb_auc:.4f} ..." if not np.isnan(xgb_auc) else "AUC(XGB): NaN ...")


    print("\n" + "=" * 80)
 
    print("=" * 80)

    if not global_best_info:
        print("未找到有效结果")
        return

    best_k = global_best_info['k']
    best_common_count = global_best_info['common_count']
    best_model_name = global_best_info['model']
    best_auc = global_best_auc
    best_features = global_best_info['features']


    fusion_cols_best = []
    for suffix in best_features:
        for r in region_col_map.keys():
            col_name = f"{r}_{suffix}"
            if col_name in X_scaled.columns:
                fusion_cols_best.append(col_name)

    X_final = X_scaled[fusion_cols_best]
    print(f"用于详细评估的统一设置: Top-{best_k} => 共同特征数 = {best_common_count}")
    print(f"选定特征: {len(best_features)} 个共同特征 (共 {X_final.shape[1]} 列输入)")
    print(f"最高AUC来源: 模型 = {best_model_name}, AUC = {best_auc:.4f}")


    print("\n-------------------------------------------------------------")
    print(f"★ 达到最大AUC ({best_auc:.4f}) 时的共同特征名列表 ★")
    print("-------------------------------------------------------------")
    for idx, feature_name in enumerate(best_features, 1):
        print(f"{idx}. {feature_name}")
    print("-------------------------------------------------------------\n")

    detailed_results = []


    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    for name, model in models_dict.items():
        accs, senss, specs, f1s, aucs = [], [], [], [], []
        ok = True

        for train_idx, test_idx in kf.split(X_final, y):
            X_train, X_test = X_final.iloc[train_idx], X_final.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            try:
                m = clone(model)
                m.fit(X_train, y_train)
                y_pred = m.predict(X_test)
                y_score = get_auc_score_vector(m, X_test)

                accs.append(accuracy_score(y_test, y_pred))
                f1s.append(f1_score(y_test, y_pred))
                aucs.append(roc_auc_score(y_test, y_score))

                cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
                tn, fp, fn, tp = cm.ravel()
                senss.append(tp / (tp + fn) if (tp + fn) > 0 else 0)
                specs.append(tn / (tn + fp) if (tn + fp) > 0 else 0)
            except Exception as e:
                ok = False
                break

        if not ok or len(aucs) == 0:
            row = {"Model": name, "AUC (95% CI)": "N/A", "_auc_mean": -np.inf}
        else:
            row = {
                "TopK": best_k,
                "CommonCount": best_common_count,
                "Model": name,
                "AUC (95% CI)": format_ci(aucs)[0],
                "Accuracy (95% CI)": format_ci(accs)[0],
                "Sensitivity (95% CI)": format_ci(senss)[0],
                "Specificity (95% CI)": format_ci(specs)[0],
                "F1 Score (95% CI)": format_ci(f1s)[0],
                "_auc_mean": float(np.mean(aucs))
            }
        detailed_results.append(row)

    res_df = pd.DataFrame(detailed_results)
    res_df = res_df.sort_values(by="_auc_mean", ascending=False).drop(columns=["_auc_mean"])
    print(">>> 所有模型在相同共同特征数下的性能对比 <<<")
    print(res_df.to_string(index=False))
    save_dir = r"E:\AF\运行结果"
    out_csv_name = "All_Models_Detailed_Performance.csv"
    full_save_path = os.path.join(save_dir, out_csv_name)
    res_df.to_csv(full_save_path, index=False, encoding='utf-8-sig')
    print(f"\n详细性能表格已保存为: {full_save_path}")

    pd.DataFrame({"Best_Common_Features": best_features}).to_csv(
        "../Best_Common_Features_Global.csv", index=False, encoding='utf-8-sig'
    )


    if len(axis_k_values) > 0:
        fig, ax1 = plt.subplots(figsize=(8, 5), dpi=1200)

        ymin_val = 0.45
        ax1.set_ylim(bottom=ymin_val, top=max(1.0, global_best_auc + 0.05))

        colors = ['#E63946', '#457B9D', '#1D3557', '#2A9D8F', '#E9C46A', '#F4A261', '#8E44AD']

        try:
            best_idx = axis_k_values.index(best_k)
        except ValueError:
            best_idx = None

        for i, (name, auc_list) in enumerate(model_results.items()):
            valid_points = [(k, a) for k, a in zip(axis_k_values, auc_list) if not np.isnan(a)]
            if len(valid_points) < 2:
                continue

            ks, aucs = zip(*valid_points)
            ks_np, aucs_np = np.array(ks), np.array(aucs)

            ks_smooth = np.linspace(ks_np.min(), ks_np.max(), 300)
            if len(ks) > 3:
                try:
                    spl = make_interp_spline(ks_np, aucs_np, k=3)
                    aucs_smooth = spl(ks_smooth)
                    aucs_smooth = np.clip(aucs_smooth, ymin_val, 1.0)
                except:
                    ks_smooth, aucs_smooth = ks_np, aucs_np
            else:
                ks_smooth, aucs_smooth = ks_np, aucs_np

            color = colors[i % len(colors)]

            auc_at_best = np.nan
            if best_idx is not None and best_idx < len(auc_list):
                auc_at_best = auc_list[best_idx]

            legend_txt = f'{name} AUC = {auc_at_best:.4f}' if not np.isnan(auc_at_best) else f'{name} (AUC: N/A)'

            ax1.plot(ks_smooth, aucs_smooth, color=color, linestyle='-', linewidth=2, alpha=0.9, label=legend_txt)

            ax1.fill_between(ks_smooth, ymin_val, aucs_smooth, color='#90EE90', alpha=0.15)

            if best_idx is not None and not np.isnan(auc_at_best):
                ax1.scatter(best_k, auc_at_best, color=color, s=35, zorder=9, edgecolors='black', linewidths=0.3)

        ax1.set_xlabel('The number of features', fontsize=14, fontname='Arial', fontweight='bold')
        ax1.set_ylabel('AUC',fontsize=14, fontname='Arial', fontweight='bold')
        ax1.grid(False)
        ax1.legend(loc='lower right', fontsize=10, frameon=True, shadow=True)

        ax2 = ax1.twiny()
        ax2.grid(False)
        ax2.set_xlim(ax1.get_xlim())
        ax2.set_xticks(axis_k_values)
        ax2.set_xticklabels(axis_common_counts, fontsize=9)
        ax2.set_xlabel('Common features of the six regions', fontsize=14, fontname='Arial', fontweight='bold', labelpad=10)

        ax1.axvline(x=best_k, color='red', linestyle='--', alpha=0.6, linewidth=1)
        ax1.scatter(best_k, best_auc, color='red', s=150, zorder=10, marker='*', edgecolors='black')
        ax1.annotate(
            f'Best model: {best_model_name}\nAUC = {best_auc:.4f}\nCommon features = {best_common_count}',
            xy=(best_k, best_auc),
            xytext=(best_k + 5, best_auc + 0.02),
            arrowprops=dict(facecolor='red', arrowstyle='->', alpha=0.6),
            fontsize=10, color='darkred', backgroundcolor='#fffdf0',
            bbox=dict(boxstyle="round,pad=0.3", fc="#fffdf0", ec="red", alpha=0.8)
        )

        plt.title('Radiomics feature selection', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        save_path = r'E:\AF\运行结果\Multi_Models_Detailed_Analysis.png'
        plt.savefig(save_path, dpi=1200)
        print(f"平滑对比图已保存为: {save_path}")
        plt.show()


if __name__ == '__main__':
    base = r"C:\Users\HP\PycharmProjects\data_process\select_feature"
    file_name = "一附院影像特征_结局.xlsx"
    file_path = os.path.join(base, file_name)

    if os.path.exists(file_path):
        find_optimal_common_features_multi_models(file_path, verbose_errors=True)
    else:
        if os.path.exists(file_name):
            find_optimal_common_features_multi_models(file_name, verbose_errors=True)
        else:
            print(f"文件不存在: {file_path}")