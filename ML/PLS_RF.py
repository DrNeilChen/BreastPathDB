import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score, precision_score, roc_curve, auc, \
    confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
import optuna
import shap
import matplotlib.pyplot as plt
import seaborn as sns


def prepare_data():
    # 指定文件路径
    file_path = 'E:\\数据挖掘\\机器学习-复现论文心脏骤停\\data-new\\data2.csv'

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
    features = filtered_data[['gender', 'avg_apsiii',
                              'avg_lods', 'avg_oasis', 'avg_sirs',
                              'avg_triglyceride', 'avg_platelet',
                              'avg_glucose', 'avg_sodium', 'avg_creatinine', 'avg_rbc',
                              'avg_hemoglobin', 'avg_wbc', 'avg_potassium', 'avg_bun', 'avg_aniongap',
                              'avg_bicarbonate', 'avg_calcium', 'avg_sofa', 'avg_sapsii', 'avg_gcs', 'weight',
                              'resp_rate',
                              'temperature', 'spo2', 'heart_rate', 'sbp', 'dbp', 'mbp', 'is_ventilator', 'crrt',
                              'charlson_comorbidity_index', 'rheumatic_disease', 'chronic_pulmonary_disease',
                              'dementia',
                              'cerebrovascular_disease', 'peripheral_vascular_disease', 'congestive_heart_failure',
                              'myocardial_infarct', 'malignant_cancer', 'renal_disease', 'severe_liver_disease',
                              'diabetes', 'mild_liver_disease', 'peptic_ulcer_disease', 'dobutamine', 'dopamine',
                              'milrinone', 'epinephrine', 'norepinephrine', 'phenylephrine', 'neuroblock', 'vasopressin'
                              ]]
    labels = filtered_data['hospital_expire_flag']
    # Replace 'F' with 0 and 'M' with 1 in the 'gender' column

    features['gender'] = features['gender'].replace({'F': 0, 'M': 1})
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

    # 打印标签的分布情况
    labels_counts = labels.value_counts()
    print(labels_counts)
    # 将筛选后的特征赋值给 new_features
    new_features = features

    # 打印筛选后的特征列名
    print("\nSelected features:")
    print(new_features.columns.tolist())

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

    train_auroc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
    test_auroc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

    train_ppv = precision_score(y_train, y_train_pred)
    test_ppv = precision_score(y_test, y_test_pred)

    train_npv = precision_score(y_train, y_train_pred, pos_label=0)
    test_npv = precision_score(y_test, y_test_pred, pos_label=0)

    return train_acc, test_acc, train_sens, test_sens, train_spec, test_spec, train_auroc, test_auroc, train_ppv, test_ppv, train_npv, test_npv, y_test, y_test_pred, model


# Apply PLS for feature selection
def pls_feature_selection(X, y, feature_names):
    pls = PLSRegression(n_components=min(X.shape[1], X.shape[0] - 1))
    pls.fit(X, y)

    # 计算VIP
    t = pls.x_scores_
    q = pls.y_loadings_
    VIP = np.sqrt(np.sum((t ** 2) @ (q.T ** 2), axis=0) / np.sum(t ** 2, axis=0))

    # 筛选VIP>1的特征
    selected_features = VIP > 1
    if np.sum(selected_features) == 0:
        selected_features = np.ones_like(selected_features, dtype=bool)  # 如果没有VIP>1的特征，则选择所有特征

    selected_feature_names = np.array(feature_names)[selected_features]
    return selected_features, selected_feature_names


# 定义目标函数
def objective(trial, features, labels, feature_names):
    # 采样超参数
    n_estimators = trial.suggest_int('n_estimators', 100, 200)
    max_depth = trial.suggest_int('max_depth', 10, 20)
    min_samples_split = trial.suggest_int('min_samples_split', 2, 10)

    # 创建模型
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, min_samples_split=min_samples_split)

    # Repeated Stratified k-fold cross-validation
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=1)
    fold_results = []

    for fold_idx, (train_index, test_index) in enumerate(rskf.split(features, labels)):
        X_train, X_test = features[train_index], features[test_index]
        y_train, y_test = labels.iloc[train_index], labels.iloc[test_index]

        # PLS特征选择
        selected_features, selected_feature_names = pls_feature_selection(X_train, y_train, feature_names)
        X_train_pls = X_train[:, selected_features]
        X_test_pls = X_test[:, selected_features]

        # 评估模型
        results = evaluate_model(model, X_train_pls, y_train, X_test_pls, y_test)
        train_acc, test_acc, train_sens, test_sens, train_spec, test_spec, train_auroc, test_auroc, train_ppv, test_ppv, train_npv, test_npv, y_test, y_test_pred, model = results

        fold_results.append({
            'fold_idx': fold_idx + 1,
            'train_index': train_index,
            'test_index': test_index,
            'train_acc': train_acc,
            'test_acc': test_acc,
            'train_sens': train_sens,
            'test_sens': test_sens,
            'train_spec': train_spec,
            'test_spec': test_spec,
            'train_auroc': train_auroc,
            'test_auroc': test_auroc,
            'train_ppv': train_ppv,
            'test_ppv': test_ppv,
            'train_npv': train_npv,
            'test_npv': test_npv,
            'selected_feature_names': selected_feature_names,
            'y_test': y_test,
            'y_test_pred': y_test_pred,
            'model': model
        })

    # 返回平均测试准确率作为Optuna优化的目标
    trial.set_user_attr("fold_results", fold_results)
    return np.mean([result['test_acc'] for result in fold_results])


def main():
    df_features, labels = prepare_data()

    feature_names = df_features.columns

    # 数据标准化
    scaler = StandardScaler()
    features = scaler.fit_transform(df_features)

    # 创建Optuna的study
    study = optuna.create_study(direction='maximize')
    study.optimize(lambda trial: objective(trial, features, labels, feature_names), n_trials=1)

    # 获取最佳试验和相应的结果
    best_trial = study.best_trial
    best_fold_results = best_trial.user_attrs["fold_results"]

    # 打印每一折的评估指标
    for result in best_fold_results:
        print(f"Fold {result['fold_idx']} evaluation metrics:")
        print(f"  Train Accuracy: {result['train_acc']:.4f}")
        print(f"  Test Accuracy: {result['test_acc']:.4f}")
        print(f"  Train Sensitivity: {result['train_sens']:.4f}")
        print(f"  Test Sensitivity: {result['test_sens']:.4f}")
        print(f"  Train Specificity: {result['train_spec']:.4f}")
        print(f"  Test Specificity: {result['test_spec']:.4f}")
        print(f"  Train AUROC: {result['train_auroc']:.4f}")
        print(f"  Test AUROC: {result['test_auroc']:.4f}")
        print(f"  Train PPV: {result['train_ppv']:.4f}")
        print(f"  Test PPV: {result['test_ppv']:.4f}")
        print(f"  Train NPV: {result['train_npv']:.4f}")
        print(f"  Test NPV: {result['test_npv']:.4f}\n")

    # 打印所有折的平均评估指标
    average_metrics = {
        'avg_train_acc': np.mean([result['train_acc'] for result in best_fold_results]),
        'avg_test_acc': np.mean([result['test_acc'] for result in best_fold_results]),
        'avg_train_sens': np.mean([result['train_sens'] for result in best_fold_results]),
        'avg_test_sens': np.mean([result['test_sens'] for result in best_fold_results]),
        'avg_train_spec': np.mean([result['train_spec'] for result in best_fold_results]),
        'avg_test_spec': np.mean([result['test_spec'] for result in best_fold_results]),
        'avg_train_auroc': np.mean([result['train_auroc'] for result in best_fold_results]),
        'avg_test_auroc': np.mean([result['test_auroc'] for result in best_fold_results]),
        'avg_train_ppv': np.mean([result['train_ppv'] for result in best_fold_results]),
        'avg_test_ppv': np.mean([result['test_ppv'] for result in best_fold_results]),
        'avg_train_npv': np.mean([result['train_npv'] for result in best_fold_results]),
        'avg_test_npv': np.mean([result['test_npv'] for result in best_fold_results]),
    }

    print("Average metrics across all folds:")
    for metric, value in average_metrics.items():
        print(f"  {metric}: {value:.4f}")

    # 找到最佳折
    best_fold_idx = np.argmax([result['test_acc'] for result in best_fold_results])
    best_fold_result = best_fold_results[best_fold_idx]

    # 打印最佳折的评估指标
    print("\nBest fold evaluation metrics:")
    print(f"  Fold {best_fold_result['fold_idx']}")
    print(f"  Train Accuracy: {best_fold_result['train_acc']:.4f}")
    print(f"  Test Accuracy: {best_fold_result['test_acc']:.4f}")
    print(f"  Train Sensitivity: {best_fold_result['train_sens']:.4f}")
    print(f"  Test Sensitivity: {best_fold_result['test_sens']:.4f}")
    print(f"  Train Specificity: {best_fold_result['train_spec']:.4f}")
    print(f"  Test Specificity: {best_fold_result['test_spec']:.4f}")
    print(f"  Train AUROC: {best_fold_result['train_auroc']:.4f}")
    print(f"  Test AUROC: {best_fold_result['test_auroc']:.4f}")
    print(f"  Train PPV: {best_fold_result['train_ppv']:.4f}")
    print(f"  Test PPV: {best_fold_result['test_ppv']:.4f}")
    print(f"  Train NPV: {best_fold_result['train_npv']:.4f}")
    print(f"  Test NPV: {best_fold_result['test_npv']:.4f}")

    # 使用最佳超参数重新训练并评估模型
    best_params = best_trial.params
    model = RandomForestClassifier(**best_params)

    # 选用最佳折中的特征进行训练
    train_index = best_fold_result['train_index']
    test_index = best_fold_result['test_index']
    X_train_final, X_test_final = features[train_index], features[test_index]
    y_train_final, y_test_final = labels.iloc[train_index], labels.iloc[test_index]

    selected_features_final, selected_feature_names_final = pls_feature_selection(X_train_final, y_train_final, feature_names)
    X_train_pls = X_train_final[:, selected_features_final]
    X_test_pls = X_test_final[:, selected_features_final]

    # Repeated 5-Fold Cross-Validation
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=1)
    all_y_test = []
    all_y_test_pred = []
    all_proba = []

    for fold_idx, (train_index, test_index) in enumerate(rskf.split(features, labels)):
        X_train_fold, X_test_fold = features[train_index], features[test_index]
        y_train_fold, y_test_fold = labels.iloc[train_index], labels.iloc[test_index]

        X_train_final_pls = X_train_fold[:, selected_features_final]
        X_test_final_pls = X_test_fold[:, selected_features_final]

        model.fit(X_train_final_pls, y_train_fold)
        y_test_pred_fold = model.predict(X_test_final_pls)
        y_proba_fold = model.predict_proba(X_test_final_pls)[:, 1]

        all_y_test.append(y_test_fold.to_list())
        all_y_test_pred.append(y_test_pred_fold)
        all_proba.append(y_proba_fold)

        # 初始化 TreeExplainer
        explainer = shap.TreeExplainer(model)
        # 计算 SHAP 值
        shap_values = explainer.shap_values(X_test_pls)
        shap.summary_plot(shap_values[:, :, 1], X_test_pls, feature_names=selected_feature_names_final)
        plt.show()

    print(f"all_proba: {len(all_proba)}")

    # Convert to numpy arrays
    all_y_test = np.array(all_y_test)
    all_y_test_pred = np.array(all_y_test_pred)
    all_proba = np.array(all_proba)

    # Plot ROC curve
    fpr, tpr, _ = roc_curve(all_y_test, all_proba)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc='lower right')
    plt.show()

    # # Plot Confusion Matrix
    # cm = confusion_matrix(all_y_test, all_y_test_pred)
    # plt.figure(figsize=(8, 6))
    # sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Negative', 'Positive'], yticklabels=['Negative', 'Positive'])
    # plt.xlabel('Predicted')
    # plt.ylabel('True')
    # plt.title('Confusion Matrix')
    # plt.show()

    # Plot Confusion Matrix
    cm = confusion_matrix(all_y_test, all_y_test_pred)
    plt.figure(figsize=(8, 6))

    # 计算混淆矩阵的每个值占总样本数的比例
    cm_percentage = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    sns.heatmap(cm_percentage, annot=True, fmt='.2f', cmap='Blues', xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix (Percentage)')
    plt.show()


if __name__ == '__main__':
    main()