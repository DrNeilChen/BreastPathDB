from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import json

# 加载Iris数据集
data = load_iris()
X = data.data
y = data.target

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 初始化随机森林模型
rf_model = RandomForestClassifier(n_estimators=100, max_depth=3, random_state=42)

# 获取模型参数
params = rf_model.get_params()

# 保存参数到 JSON 文件
with open('rf_before_clf_params.json', 'w') as f:
    json.dump(params, f, indent=4)

# 未调用fit前进行预测（这会引发错误）
try:
    predictions_before_fit = rf_model.predict(X_test)
except Exception as e:
    print("Error before fitting the model:", e)

# 调用fit方法进行模型训练
rf_model.fit(X_train, y_train)

# 获取模型参数
_params = rf_model.get_params()

# 保存参数到 JSON 文件
with open('rf_after_clf_params.json', 'w') as f:
    json.dump(_params, f, indent=4)

# fit后进行预测
predictions_after_fit = rf_model.predict(X_test)
print("Predictions after fitting the model:", predictions_after_fit)
