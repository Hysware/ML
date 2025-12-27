# from sklearn.datasets import load_iris
#
# import pandas as pd
# import seaborn as sns
# import matplotlib.pyplot as plt
#
# iris = load_iris()
# X = iris.data      # 特征 (150, 4)
# y = iris.target    # 标签 (150,)
# print(X,y)
# print(X.shape)
# print(y[:10])
# print(iris.target_names)
# print(iris.feature_names)
#
# df = pd.DataFrame(X, columns=iris.feature_names)
# df["label"] = y
#
# sns.pairplot(df, hue="label")
# plt.show()


from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report

# 1. 载入数据
iris = load_iris()
X = iris.data
y = iris.target

print(iris.target_names)
print(iris.feature_names)

# 2. 划分训练集 / 测试集（关键步骤）
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# 3. 建立基线模型（逻辑回归）
clf = LogisticRegression(max_iter=200)
clf.fit(X_train, y_train)

# 4. 预测
y_pred = clf.predict(X_test)

# 5. 评估
print("Accuracy:", clf.score(X_test, y_test))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))


