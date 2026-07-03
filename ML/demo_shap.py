
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from scipy.stats import t
import optuna
import matplotlib.pyplot as plt
import seaborn as sns
import shap  # SHAP库

# from machine_learning import prepare_data

FEATURE_NAME = ['gender', 'avg_apsiii',
    'avg_lods', 'avg_oasis', 'avg_sirs',
    'avg_triglyceride', 'avg_platelet',
    'avg_glucose', 'avg_sodium', 'avg_creatinine', 'avg_rbc',
    'avg_hemoglobin', 'avg_wbc', 'avg_potassium', 'avg_bun', 'avg_aniongap',
    'avg_bicarbonate', 'avg_calcium', 'avg_sofa', 'avg_sapsii', 'avg_gcs', 'weight', 'resp_rate',
    'temperature', 'spo2', 'heart_rate', 'sbp', 'dbp', 'mbp', 'is_ventilator', 'crrt',
    'charlson_comorbidity_index', 'rheumatic_disease', 'chronic_pulmonary_disease', 'dementia',
    'cerebrovascular_disease', 'peripheral_vascular_disease', 'congestive_heart_failure',
    'myocardial_infarct', 'malignant_cancer', 'renal_disease', 'severe_liver_disease',
    'diabetes', 'mild_liver_disease', 'peptic_ulcer_disease', 'dobutamine', 'dopamine',
    'milrinone', 'epinephrine', 'norepinephrine', 'phenylephrine', 'neuroblock', 'vasopressin'
     ]

def prepare_data():
    # 指定文件路径
    file_path = r'E:\\数据挖掘\\机器学习-复现论文心脏骤停\\data-new\\data2.csv'

    # 读取CSV文件
    data = pd.read_csv(file_path)
    data.head()
    # 展示列名
    column_names = data.columns
    print("列名如下：")
    print(column_names)
    print(data.shape)
    # 删除年龄小于18岁的患者
    print("Original data shape:", data.shape)
    filtered_data1 = data[data['admission_age'] >= 18]
    print("After removing patients younger than 18:", filtered_data1.shape)
    # 删除患有癌症的患者
    filtered_data2 = filtered_data1[filtered_data1['malignant_cancer'] != 1]
    print("After removing patients with malignant cancer:", filtered_data2.shape)
    # 删除ICU住院时间小于3小时的患者
    filtered_data3 = filtered_data2[filtered_data2['los_icu'] >= 0.125]
    print("After removing patients with ICU stay less than 3 hours:", filtered_data3.shape)
    filtered_data = filtered_data3
    # Separate features and labels
    features = filtered_data[FEATURE_NAME]
    labels = filtered_data['hospital_expire_flag']
    # Replace 'F' with 0 and 'M' with 1 in the 'gender' column

    features['gender'] =  features['gender'].replace({'F': 0, 'M': 1})
    # 打印存在 NaN 值的列
    nan_columns = features.columns[features.isna().any()].tolist()
    print(f"Columns with NaN values: {nan_columns}")


    # 打印每个存在 NaN 值列的 NaN 值比例
    for col in nan_columns:
        nan_ratio = features[col].isna().mean()
        print(f"Column: {col}, NaN ratio: {nan_ratio:.2%}")
    # 初始化要删除的列列表
    columns_to_drop = []


    # 打印每个存在 NaN 值列的 NaN 值比例，删除超过 20% 的列
    for col in nan_columns:
        nan_ratio = features[col].isna().mean()
        print(f"Column: {col}, NaN ratio: {nan_ratio:.2%}")
        if nan_ratio > 0.20:
            columns_to_drop.append(col)

    # 删除超过 20% 缺失值的列
    features.drop(columns=columns_to_drop, inplace=True)
    print(f"\nColumns dropped: {columns_to_drop}")

    # 用中位数填充剩余 NaN 值
    features.fillna(features.median(), inplace=True)

    # 检查填充后的 NaN 值
    print("\nChecking for NaN values after filling:")
    print(features.isna().sum())

    print("\nFeatures data after filling NaN values:")
    print(features.shape)
    labels_counts = labels.value_counts()
    print(labels_counts)

    return features, labels

# 定义评估模型的函数
def evaluate_model(model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)

    train_sens = recall_score(y_train, y_train_pred)
    test_sens = recall_score(y_test, y_test_pred)

    train_spec = recall_score(y_train, y_train_pred, pos_label=0)
    test_spec = recall_score(y_test, y_test_pred, pos_label=0)

    return train_acc, test_acc, train_sens, test_sens, train_spec, test_spec, y_test, y_test_pred



# 定义目标函数
def objective(trial, features, labels, columns):
    # 采样超参数
    n_estimators = trial.suggest_int('n_estimators', 100, 200)
    max_depth = trial.suggest_int('max_depth', 10, 20)
    min_samples_split = trial.suggest_int('min_samples_split', 2, 10)

    # 创建模型
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, min_samples_split=min_samples_split)

    # Repeated Stratified k-fold cross-validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)
    fold_results = []
    all_y_true = []
    all_y_pred = []
    shap_values_all_folds = []
    num, dim = features.shape

    for train_index, test_index in skf.split(features, labels):
        X_train, X_test = features[train_index], features[test_index]
        y_train, y_test = labels.iloc[train_index], labels.iloc[test_index]

        # PLS进行特征筛选
        pls = PLSRegression(n_components=dim)
        pls.fit(X_train, y_train)

        # 计算VIP
        t = pls.x_scores_
        w = pls.x_weights_
        q = pls.y_loadings_
        VIP = np.sqrt(np.sum((t ** 2) @ (q.T ** 2), axis=0) / np.sum(t ** 2, axis=0))

        # 筛选VIP>1的特征
        selected_features = VIP > 1
        if np.sum(selected_features) == 0:
            selected_features = np.ones_like(selected_features, dtype=bool)  # 如果没有VIP>1的特征，则选择所有特征

        X_train_pls = X_train[:, selected_features]
        X_test_pls = X_test[:, selected_features]
        # selected_feature_names = FEATURE_NAME[selected_features]
        selected_feature_names = np.array(columns)[selected_features]


        # 评估模型
        train_acc, test_acc, train_sens, test_sens, train_spec, test_spec, y_test_true, y_test_pred = evaluate_model(model, X_train_pls, y_train, X_test_pls, y_test)

        fold_results.append({
            'train_acc': train_acc,
            'test_acc': test_acc,
            'train_sens': train_sens,
            'test_sens': test_sens,
            'train_spec': train_spec,
            'test_spec': test_spec,
            'y_test_true': y_test_true,
            'y_test_pred': y_test_pred,
            'selected_features': selected_features
        })

        all_y_true.extend(y_test_true)
        all_y_pred.extend(y_test_pred)

        # 初始化 TreeExplainer
        explainer = shap.TreeExplainer(model)
        # 计算 SHAP 值
        shap_values = explainer.shap_values(X_test_pls)

        # 绘制 SHAP summary plot
        for i in range(2):
            plt.figure(figsize=(10, 6))
            shap.summary_plot(shap_values[:, :, i], X_test_pls, feature_names=selected_feature_names)
            # plt.title(f'SHAP Summary Plot for class {i}')
            plt.show()

    # 计算ROC曲线和AUC
    fpr, tpr, _ = roc_curve(all_y_true, all_y_pred)
    roc_auc = auc(fpr, tpr)

    # 返回平均测试准确率作为Optuna优化的目标
    trial.set_user_attr("fold_results", fold_results)  # Store fold results in trial attributes
    trial.set_user_attr("all_y_true", all_y_true)  # Store all_y_true in trial attributes
    trial.set_user_attr("all_y_pred", all_y_pred)  # Store all_y_pred in trial attributes
    trial.set_user_attr("shap_values_all_folds", shap_values_all_folds)  # Store shap values in trial attributes
    return np.mean([result['test_acc'] for result in fold_results])



def main():

    df_features, labels = prepare_data()

    columns = df_features.columns

    # 数据标准化
    scaler = StandardScaler()
    features = scaler.fit_transform(df_features)

    # 创建Optuna的study
    study = optuna.create_study(direction='maximize')
    study.optimize(lambda trial: objective(trial, features, labels, columns), n_trials=5)  # 运行50次试验来优化超参数

    # 获取最佳试验和相应的结果
    best_trial = study.best_trial
    fold_results = best_trial.user_attrs["fold_results"]
    all_y_true = best_trial.user_attrs["all_y_true"]
    all_y_pred = best_trial.user_attrs["all_y_pred"]
    shap_values_all_folds = best_trial.user_attrs["shap_values_all_folds"]

    # 输出最佳超参数
    print('Best trial parameters:', best_trial.params)

    # 将结果转换为 NumPy 数组以便计算平均值和标准差
    results_array = np.array \
        ([[r['train_acc'], r['test_acc'], r['train_sens'], r['test_sens'], r['train_spec'], r['test_spec']] for r in
          fold_results])
    mean_results = np.mean(results_array, axis=0)
    std_results = np.std(results_array, axis=0)
    n = len(fold_results)

    # 计算95%的置信区间
    confidence_interval = 0.95
    z = t.ppf((1 + confidence_interval) / 2., n - 1)

    ci_lower = mean_results - z * (std_results / np.sqrt(n))
    ci_upper = mean_results + z * (std_results / np.sqrt(n))

    # 输出平均值、标准差和95%置信区间
    metrics = ['Train Accuracy', 'Test Accuracy', 'Train Sensitivity', 'Test Sensitivity', 'Train Specificity',
               'Test Specificity']
    for i, metric in enumerate(metrics):
        print \
            (
                f'{metric}: Mean = {mean_results[i]:.4f}, Std = {std_results[i]:.4f}, 95% CI = [{ci_lower[i]:.4f}, {ci_upper[i]:.4f}]')

    # 计算平均混淆矩阵
    avg_cm = np.mean([confusion_matrix(result['y_test_true'], result['y_test_pred']) for result in fold_results],
                     axis=0)

    # 绘制平均混淆矩阵
    plt.figure(figsize=(8, 6))
    sns.heatmap(avg_cm / np.sum(avg_cm), annot=True, fmt='.2%', cmap='Blues', xticklabels=['Class 0', 'Class 1'],
                yticklabels=['Class 0', 'Class 1'])
    plt.title('Average Confusion Matrix (Percentage)')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.show()

    # 绘制ROC曲线
    fpr, tpr, _ = roc_curve(all_y_true, all_y_pred)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc='lower right')
    plt.show()

    # 计算平均SHAP值
    mean_shap_values = np.mean(np.array(shap_values_all_folds), axis=0)

    # 绘制平均SHAP图
    plt.figure(figsize=(10, 8))
    shap.summary_plot(mean_shap_values, features)


if __name__ == "__main__":
    main()