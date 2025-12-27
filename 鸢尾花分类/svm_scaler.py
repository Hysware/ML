from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, classification_report

# =========================
# 1. 载入数据
# =========================
iris = load_iris()
X = iris.data
y = iris.target

print(iris.target_names)
print(iris.feature_names)

# =========================
# 2. 划分训练 / 测试集
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# =========================
# 3. 特征标准化（非常关键）
# =========================
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)  # 只在训练集上 fit
X_test_s  = scaler.transform(X_test)       # 测试集只 transform

# =========================
# 4. Linear SVM
# =========================
clf = SVC(kernel="linear", C=1.0)
clf.fit(X_train_s, y_train)

# =========================
# 5. 预测 & 评估
# =========================
y_pred = clf.predict(X_test_s)

print("Accuracy:", clf.score(X_test_s, y_test))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
