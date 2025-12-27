# svm_scaler_gridsearch.py

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# =========================
# 1. 加载数据
# =========================
iris = load_iris()
X = iris.data
y = iris.target

print(iris.target_names)
print(iris.feature_names)

# =========================
# 2. 划分训练集 / 测试集
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# =========================
# 3. 构建 Pipeline
# =========================
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC())
])

# =========================
# 4. 设置参数网格
# =========================
param_grid = {
    "svm__C": [0.1, 1, 10, 100],
    "svm__gamma": [0.01, 0.1, 1, 10],
    "svm__kernel": ["rbf"]
}

# =========================
# 5. GridSearch + 交叉验证
# =========================
grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

grid.fit(X_train, y_train)

# =========================
# 6. 输出最优参数
# =========================
print("\nBest parameters:")
print(grid.best_params_)

# =========================
# 7. 在测试集上评估
# =========================
best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification report:\n", classification_report(y_test, y_pred))
