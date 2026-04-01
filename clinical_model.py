import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, confusion_matrix, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import os

from matplotlib import rcParams

plt.style.use('seaborn-v0_8-whitegrid')


rcParams['font.family'] = 'Arial'


rcParams['font.sans-serif'] = ['SimHei', 'Arial']

rcParams['axes.unicode_minus'] = False


# ==========================================
# 1. Data Reading and Preprocessing
# ==========================================
def load_and_preprocess_data(file_path):
    print(f"正在读取数据: {file_path}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ 找不到文件: {file_path}")

 
    try:
        df = pd.read_csv(file_path, encoding='utf-8')
    except UnicodeDecodeError:
        print(f"⚠️ UTF-8 读取失败，尝试使用 GBK 编码...")
        df = pd.read_csv(file_path, encoding='gbk')
    except Exception as e:
        # 如果是 Excel 后缀但用户说是 csv，尝试 read_excel
        if file_path.endswith('.xlsx') or file_path.endswith('.xls'):
            df = pd.read_excel(file_path)
        else:
            raise e

    
    target_col = '电复律'
    if target_col not in df.columns:
        raise ValueError(f"❌ 数据中找不到结局变量列: '{target_col}'")



    exclude_cols = [target_col, 'patient_sn', 'ID', '住院号', 'filename', 'Unnamed: 0']


    feature_cols = [c for c in df.columns if c not in exclude_cols]
    X = df[feature_cols].select_dtypes(include=[np.number])
    y = df[target_col]

    print(f"✅ 数据加载成功!")
    print(f"   - 总样本量: {len(df)}")
    print(f"   - 特征数量: {X.shape[1]}")
    print(f"   - 特征列表: {X.columns.tolist()}")


    print("\n🔄 正在进行数据集划分 (70% 训练集, 30% 测试集)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )


    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X.columns)

    return X_train_scaled, X_test_scaled, y_train, y_test


# ==========================================
# 2. Define the Model Library
# ==========================================
def get_models():
    models = {
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=2000),
        "SVM": SVC(probability=True, random_state=42),
        "KNN": KNeighborsClassifier(),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": xgb.XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
    }
    return models


# ==========================================
#3. Helper Function: Bootstrap Calculation of 95% CI
# ==========================================
def calculate_metrics_with_ci(y_true, y_pred, y_pred_prob, n_bootstraps=1000, seed=42):
    rng = np.random.RandomState(seed)

  
    auc_base = roc_auc_score(y_true, y_pred_prob)
    acc_base = accuracy_score(y_true, y_pred)
    f1_base = f1_score(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sens_base = tp / (tp + fn) if (tp + fn) > 0 else 0
    spec_base = tn / (tn + fp) if (tn + fp) > 0 else 0

    # Bootstrap
    aucs, accs, f1s, senss, specs = [], [], [], [], []
    y_true_np = np.array(y_true)
    y_pred_np = np.array(y_pred)
    y_pred_prob_np = np.array(y_pred_prob)
    n_samples = len(y_true_np)

    for i in range(n_bootstraps):
        indices = rng.randint(0, n_samples, n_samples)
        if len(np.unique(y_true_np[indices])) < 2:
            continue

        aucs.append(roc_auc_score(y_true_np[indices], y_pred_prob_np[indices]))
        accs.append(accuracy_score(y_true_np[indices], y_pred_np[indices]))
        f1s.append(f1_score(y_true_np[indices], y_pred_np[indices]))

        tn_b, fp_b, fn_b, tp_b = confusion_matrix(y_true_np[indices], y_pred_np[indices]).ravel()
        senss.append(tp_b / (tp_b + fn_b) if (tp_b + fn_b) > 0 else 0)
        specs.append(tn_b / (tn_b + fp_b) if (tn_b + fp_b) > 0 else 0)

    def get_ci(values):
        return np.percentile(values, [2.5, 97.5])

    metrics = {
        'AUC': (auc_base, get_ci(aucs)),
        'Accuracy': (acc_base, get_ci(accs)),
        'F1_Score': (f1_base, get_ci(f1s)),
        'Sensitivity': (sens_base, get_ci(senss)),
        'Specificity': (spec_base, get_ci(specs))
    }
    return metrics


# ==========================================
# 4. Training, Evaluation, and Plotting
# ==========================================
def train_and_evaluate(X_train, X_test, y_train, y_test, output_dir):
    models = get_models()
    results = []

    plt.figure(figsize=(8, 6), dpi=1200)


    for name, model in models.items():
        print(f"   正在处理: {name} ...")
        model.fit(X_train, y_train)

        y_pred_prob = model.predict_proba(X_test)[:, 1]
        y_pred = model.predict(X_test)

        # 计算指标
        metrics = calculate_metrics_with_ci(y_test, y_pred, y_pred_prob)

        row = {'Model': name}
        for k, v in metrics.items():
            val, (lower, upper) = v
            val_str = f"{val:.3f} ({lower:.3f}-{upper:.3f})"
            row[k] = val_str

        results.append(row)

  
        fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
        auc_val, (auc_low, auc_high) = metrics['AUC']
        # label_str = f'{name} (AUC={auc_val:.3f} [{auc_low:.3f}-{auc_high:.3f}])'
        label_str = f'{name} : AUC={auc_val:.3f}({auc_low:.3f}-{auc_high:.3f})'
        plt.plot(fpr, tpr, lw=2, label=label_str)


    plt.plot([0, 1], [0, 1], linestyle='--', lw=2, color='grey')
    plt.xlim([-0.02, 1.0])
    plt.ylim([0.0, 1.02])
    # plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
    # plt.ylabel('True Positive Rate (Sensitivity)', fontsize=12)
    plt.xlabel('1 - Specificity',
               fontsize=14, fontname='Arial', fontweight='bold')
    plt.ylabel('Sensitivity',
               fontsize=14, fontname='Arial', fontweight='bold')

    plt.title('ROC Curves of Clinical Model ', fontsize=15, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10, frameon=True)
    plt.grid(True, linestyle='--', alpha=0.5)

    plot_path = os.path.join(output_dir, "Clinical_ROC_Curve.png")
    plt.savefig(plot_path)
    print(f"\n📈 ROC 曲线图已保存至: {plot_path}")

    return pd.DataFrame(results)


# ==========================================
#Main Program Entry
# ==========================================
if __name__ == "__main__":

    file_path = r"E:\AF\运行结果\临床筛选_first_1.csv"


    output_dir = os.path.dirname(file_path)
    if not os.path.exists(output_dir):
 
        output_dir = "."

    try:

        X_train, X_test, y_train, y_test = load_and_preprocess_data(file_path)

        results_df = train_and_evaluate(X_train, X_test, y_train, y_test, output_dir)


        display_cols = ['Model', 'AUC', 'Accuracy', 'F1_Score', 'Sensitivity', 'Specificity']
        final_table = results_df[display_cols]

        table_path = os.path.join(output_dir, "Clinical_Model_Performance.csv")
        final_table.to_csv(table_path, index=False, encoding='utf-8-sig')

        print(final_table)


    except Exception as e:
        print(f"\n❌ 程序发生错误: {e}")