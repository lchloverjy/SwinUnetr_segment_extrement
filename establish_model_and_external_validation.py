import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
import xgboost as xgb
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, confusion_matrix, roc_curve, auc
from scipy import stats
from scipy.interpolate import PchipInterpolator

import warnings


warnings.filterwarnings('ignore')


from matplotlib import rcParams

plt.style.use('seaborn-v0_8-whitegrid')
rcParams['font.family'] = 'Arial'
rcParams['font.sans-serif'] = ['SimHei', 'Arial']
rcParams['axes.unicode_minus'] = False


RANDOM_SEED = 618
np.random.seed(RANDOM_SEED)


# 1. Training Data (First Affiliated Hospital)

TRAIN_FILE = r"G:\备份文件\Desktop\有用的数据\一附院\联合\最终合并筛选数据.xlsx"

# 2. List of External Validation Data
EXTERNAL_FILES = [
    # r"C:\Users\HP\Desktop\有用的数据\新建文件夹\所有筛选出来的验证影像临床特征.csv",
    # r"C:\Users\HP\Desktop\有用的数据\新建文件夹\所有筛选出来的验证影像临床特征_combat.csv"
    r"G:\备份文件\Desktop\有用的数据\新建文件夹\所有筛选出来的验证影像临床特征.csv",
    r"G:\备份文件\Desktop\有用的数据\新建文件夹\所有筛选出来的验证影像临床特征_combat.csv"
]

TARGET_COL = '电复律'

# Definition of Imaging Features
SELECTED_SUFFIXES = [
    "original_shape_SurfaceArea", "original_glszm_LargeAreaLowGrayLevelEmphasis",
    "original_gldm_DependenceEntropy", "original_glcm_Id",
    "original_glrlm_RunLengthNonUniformityNormalized", "original_gldm_DependenceNonUniformityNormalized",
    "original_glszm_LargeAreaEmphasis", "original_glszm_SmallAreaEmphasis",
    "original_shape_Sphericity", "original_glszm_ZonePercentage",
    "original_shape_MinorAxisLength", "original_glcm_Idm",
    "original_gldm_LowGrayLevelEmphasis", "original_glrlm_RunVariance",
    "original_glrlm_ShortRunLowGrayLevelEmphasis", "original_shape_LeastAxisLength",
    "original_glrlm_LongRunEmphasis", "original_glcm_DifferenceAverage",
    "original_glcm_Idn", "original_gldm_LargeDependenceLowGrayLevelEmphasis",
    "original_glcm_MCC", "original_gldm_DependenceNonUniformity",
    "original_glrlm_ShortRunEmphasis", "original_glszm_ZoneVariance",
    "original_glrlm_RunEntropy", "original_shape_Maximum2DDiameterColumn",
    "original_glcm_Correlation", "original_glcm_DifferenceEntropy",
    "original_glszm_SizeZoneNonUniformityNormalized", "original_glrlm_RunPercentage",
    "original_shape_MajorAxisLength", "original_gldm_LargeDependenceEmphasis",
    "original_glcm_Imc1", "original_shape_Maximum2DDiameterSlice",
    "original_glszm_SizeZoneNonUniformity", "original_firstorder_Median",
    "original_glrlm_LowGrayLevelRunEmphasis", "original_gldm_SmallDependenceEmphasis",
    "original_shape_Maximum3DDiameter"
]
REGIONS = ['LA', 'LAA', 'LV', 'PV', 'RA', 'RV']


# ==========================================
# Helper function
# ==========================================
def format_ci(data, confidence=0.95):
    a = 1.0 * np.array(data)
    n = len(a)
    m, se = np.mean(a), stats.sem(a)
    h = se * stats.t.ppf((1 + confidence) / 2., n - 1)
    return f"{m:.3f} ({m - h:.3f}-{m + h:.3f})"


def get_ci_values(data, confidence=0.95):
    a = 1.0 * np.array(data)
    n = len(a)
    m, se = np.mean(a), stats.sem(a)
    h = se * stats.t.ppf((1 + confidence) / 2., n - 1)
    return m - h, m + h


def get_auc_score_vector(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict(X)


def load_dataset(path):
    print(f"  读取文件: {os.path.basename(path)}")
    if not os.path.exists(path):
        raise FileNotFoundError(f"文件不存在: {path}")
    try:
        if path.endswith('.csv'):
            return pd.read_csv(path, encoding='gbk')
        else:
            return pd.read_excel(path)
    except:
        return pd.read_csv(path, encoding='utf-8')


# ==========================================
# General Evaluation Function
# ==========================================
def evaluate_and_plot(models, X, y, tag, output_dir):
    print(f"\n⚡ 正在评估: {tag} ...")

    results = []
    plt.figure(figsize=(8, 6), dpi=1200)
    colors = ['#E63946', '#457B9D', '#1D3557', '#2A9D8F', '#E9C46A', '#F4A261']

    n_bootstraps = 1000
    rng = np.random.RandomState(RANDOM_SEED)
    y_np = np.array(y)

    for i, (name, model) in enumerate(models.items()):
        # predict
        y_pred = model.predict(X)
        y_prob = get_auc_score_vector(model, X)
        y_prob_np = np.array(y_prob)
        y_pred_np = np.array(y_pred)

        # Original Indicator
        auc_val = roc_auc_score(y, y_prob)

        # --- Bootstrap calculates the CI for all metrics ---
        aucs_boot = []
        accs_boot = []
        f1s_boot = []
        sens_boot = []
        specs_boot = []

        for _ in range(n_bootstraps):
            indices = rng.randint(0, len(y_np), len(y_np))
            if len(np.unique(y_np[indices])) < 2: continue

     
            y_sample = y_np[indices]
            y_prob_sample = y_prob_np[indices]
            y_pred_sample = y_pred_np[indices]

            # Calculate various indicators
            aucs_boot.append(roc_auc_score(y_sample, y_prob_sample))
            accs_boot.append(accuracy_score(y_sample, y_pred_sample))
            f1s_boot.append(f1_score(y_sample, y_pred_sample))

            tn, fp, fn, tp = confusion_matrix(y_sample, y_pred_sample).ravel()
            sens_boot.append(tp / (tp + fn) if (tp + fn) > 0 else 0)
            specs_boot.append(tn / (tn + fp) if (tn + fp) > 0 else 0)

        # Obtain the numerical CI of AUC for plotting
        auc_low, auc_high = get_ci_values(aucs_boot)

        results.append({
            'Dataset': tag,
            'Model': name,
            'AUC (95% CI)': format_ci(aucs_boot),
            'Accuracy (95% CI)': format_ci(accs_boot),
            'F1 Score (95% CI)': format_ci(f1s_boot),
            'Sensitivity (95% CI)': format_ci(sens_boot),
            'Specificity (95% CI)': format_ci(specs_boot),
            '_sort_key': auc_val
        })

        # Plot a smooth ROC
        fpr, tpr, _ = roc_curve(y, y_prob)
        label_str = f'{name} :AUC={auc_val:.3f} (95%CI:{auc_low:.3f}-{auc_high:.3f})'

        if len(fpr) > 5:
            try:
                df_roc = pd.DataFrame({'fpr': fpr, 'tpr': tpr}).groupby('fpr').max().reset_index()
                x_fit = np.r_[0, df_roc['fpr'].values, 1]
                y_fit = np.r_[0, df_roc['tpr'].values, 1]
                pchip = PchipInterpolator(x_fit, y_fit)
                x_new = np.linspace(0, 1, 300)
                y_smooth = pchip(x_new)
                y_smooth = np.clip(y_smooth, 0, 1)
                plt.plot(x_new, y_smooth, lw=2, color=colors[i], label=label_str)
            except:
                plt.plot(fpr, tpr, lw=2, color=colors[i], label=label_str)
        else:
            plt.plot(fpr, tpr, lw=2, color=colors[i], label=label_str)

    # Save the form
    res_df = pd.DataFrame(results).sort_values(by='_sort_key', ascending=False).drop(columns=['_sort_key'])
    safe_tag = tag.replace(" ", "_").replace("(", "").replace(")", "")
    csv_path = os.path.join(output_dir, f"Performance_Table_{safe_tag}.csv")
    res_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
   # print(f"   表已保存: {os.path.basename(csv_path)}")

    # Save image
    plt.plot([0, 1], [0, 1], 'k--', lw=2, color='grey')
    plt.xlim([-0.02, 1.0])
    plt.ylim([0.0, 1.02])
    plt.xlabel('1 - Specificity', fontsize=14, fontweight='bold', fontname='Arial')
    plt.ylabel('Sensitivity', fontsize=14, fontweight='bold', fontname='Arial')
    plt.title(f'External Validation ROC: ComBat Data', fontsize=16, fontweight='bold')
    plt.legend(loc="lower right", fontsize=8, frameon=True)
    plt.grid(True, linestyle='--', alpha=0.5)

    png_path = os.path.join(output_dir, f"ROC_Curve_{safe_tag}.png")
    plt.savefig(png_path, dpi=1200)
    print(f"   图已保存: {os.path.basename(png_path)}")
    plt.close()


# ==========================================
# Main Process
# ==========================================
def main():
    print("\n" + "=" * 60)
    print("🚀 第一阶段：模型训练 (基于一附院 70% 训练集)")
    print("=" * 60)

    # 1. Load training data
    df_train_full = load_dataset(TRAIN_FILE)

   
    output_dir = os.path.dirname(TRAIN_FILE)

    # 2. Feature Recognition
    radiomics_features = [f"{r}_{suffix}" for r in REGIONS for suffix in SELECTED_SUFFIXES]
    radiomics_cols = [c for c in radiomics_features if c in df_train_full.columns]

    exclude_cols = [TARGET_COL, 'patient_sn', 'ID', '住院号', 'filename', 'Unnamed: 0', 'batch', 'label']
    clinical_cols = [c for c in df_train_full.columns if c not in exclude_cols and c not in radiomics_cols]
    clinical_cols = df_train_full[clinical_cols].select_dtypes(include=[np.number]).columns.tolist()

    print(f"  影像特征数: {len(radiomics_cols)}")
    print(f"  临床特征数: {len(clinical_cols)}")

    X_rad = df_train_full[radiomics_cols]
    X_cli = df_train_full[clinical_cols]
    y = df_train_full[TARGET_COL]

    # 3. Split the dataset (7:3)
    X_train_rad, X_test_rad, y_train, y_test = train_test_split(
        X_rad, y, test_size=0.3, random_state=RANDOM_SEED, stratify=y
    )

    X_train_cli = X_cli.loc[X_train_rad.index]
    X_test_cli = X_cli.loc[X_test_rad.index]


    train_clinical_data = X_train_cli.copy()  # Copy clinical features of the training set
    train_clinical_data[TARGET_COL] = y_train  
    train_clinical_data['住院号'] = df_train_full.loc[X_train_rad.index, '住院号']  
    train_clinical_data.to_csv('train_clinical_data_with_hospital_id.csv', index=False,
                               encoding='utf-8-sig')  

    #Output the clinical data of the test set (clinical features, labels, hospitalization number)
    test_clinical_data = X_test_cli.copy()  
    test_clinical_data[TARGET_COL] = y_test  
    test_clinical_data['住院号'] = df_train_full.loc[X_test_rad.index, '住院号']  
    test_clinical_data.to_csv('test_clinical_data_with_hospital_id.csv', index=False, encoding='utf-8-sig')  # 保存为CSV文件

    # 4.Train Scaler (based on 70% of the training set)
    scaler_rad = StandardScaler()
    X_train_rad_sc = pd.DataFrame(scaler_rad.fit_transform(X_train_rad), columns=radiomics_cols)
    X_test_rad_sc = pd.DataFrame(scaler_rad.transform(X_test_rad), columns=radiomics_cols)  # Transform test set

    scaler_cli = StandardScaler()
    X_train_cli_sc = pd.DataFrame(scaler_cli.fit_transform(X_train_cli), columns=clinical_cols)
    X_test_cli_sc = pd.DataFrame(scaler_cli.transform(X_test_cli), columns=clinical_cols)  # Transform test set

    # 5. Train Rad-Score model (SVM)
    print("  正在训练 Rad-Score 模型...")
    rad_model = SVC(kernel='rbf', probability=True, random_state=RANDOM_SEED)
    rad_model.fit(X_train_rad_sc, y_train)

    # 6. Construct fused data (training set)
    rad_score_train = rad_model.predict_proba(X_train_rad_sc)[:, 1]
    X_train_final = X_train_cli_sc.copy()
    X_train_final['Rad_Score'] = rad_score_train

    # 7. Build Fusion Data (Internal Validation Set - 30% Test Set)
    rad_score_test = rad_model.predict_proba(X_test_rad_sc)[:, 1]
    X_test_final = X_test_cli_sc.copy()
    X_test_final['Rad_Score'] = rad_score_test

    # 8. Train the final 6 models
    print("  正在训练 6 种融合模型...")
    models = {
        'Logistic Regression': LogisticRegression(max_iter=2000, random_state=RANDOM_SEED),
        'SVM': SVC(probability=True, kernel='rbf', random_state=RANDOM_SEED),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'Naive Bayes': GaussianNB(),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED),
        'XGBoost': xgb.XGBClassifier(n_estimators=100, random_state=RANDOM_SEED, n_jobs=1, eval_metric='logloss',
                                     tree_method='hist')
    }

    for name, model in models.items():
        model.fit(X_train_final, y_train)

    print("✅ 模型训练完成！")

    # ---------------------------------------------------------
    # 2. Internal validation phase (evaluated on 30% of the test set)
    # ---------------------------------------------------------
    print("\n" + "=" * 60)
    print("🔍 第二阶段：内部验证 (30% Test Set)")
    print("=" * 60)

    evaluate_and_plot(models, X_test_final, y_test, "Internal Validation (Test Set)", output_dir)

    # ---------------------------------------------------------
    # 3. External Validation Phase
    # ---------------------------------------------------------
    ext_output_dir = os.path.dirname(EXTERNAL_FILES[0])

    for ext_path in EXTERNAL_FILES:
        file_name = os.path.basename(ext_path)
        tag = "ComBat" if "combat" in file_name.lower() else "Original"
        save_base_name = os.path.splitext(file_name)[0]

        print(f"\n" + "=" * 60)
        print(f"🌍 第三阶段：外部验证 - {tag} ({file_name})")
        print("=" * 60)

        try:
            
            df_ext = load_dataset(ext_path)

            if TARGET_COL not in df_ext.columns:
                print(f"⚠️ 跳过: 缺少结局变量")
                continue

            
            X_ext_rad = df_ext[radiomics_cols]
            X_ext_cli = df_ext[clinical_cols]
            y_ext = df_ext[TARGET_COL]

            
            X_ext_rad_sc = pd.DataFrame(scaler_rad.transform(X_ext_rad), columns=radiomics_cols)
            X_ext_cli_sc = pd.DataFrame(scaler_cli.transform(X_ext_cli), columns=clinical_cols)

            
            rad_score_ext = rad_model.predict_proba(X_ext_rad_sc)[:, 1]

       
            X_ext_final = X_ext_cli_sc.copy()
            X_ext_final['Rad_Score'] = rad_score_ext

         
            evaluate_and_plot(models, X_ext_final, y_ext, f"External Validation {tag}", ext_output_dir)

        except Exception as e:
            print(f"❌ 错误: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()