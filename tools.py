import pandas as pd
from langchain_core.tools import tool
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import datetime

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib
import os

# 设置中文字体（Mac 系统）
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']  # Mac 自带的中文字体
plt.rcParams['axes.unicode_minus'] = False              # 解决负号显示问题

CSV_PATH = "./data/titanic_cleaned.csv"

def _read_csv():
    try:
        df_csv = pd.read_csv(CSV_PATH)
        return df_csv
    except FileNotFoundError:
        print("错误：文件不存在")
        return None
    except Exception as e:
        print(f"读取数据文件时出错：{str(e)}")
        return None
    
@tool
def data_summary() -> str:
    """
    对 Titanic 数据文档进行基本的数据分析。
    包括每一列（如果是数字）的均值、方差、最大值、最小值。
    """
    
    df_csv = _read_csv()
    if df_csv is None:
        return "错误：无法读取数据文件"

    return df_csv.describe().to_string()

@tool
def draw_distribution(col_name: str) -> str:
    """
    对 csv 中的某一列的数据分布进行绘图。

    Args:
        col_name: 要绘制的分布图的具体列名。
    """

    df_csv = _read_csv()
    if df_csv is None:
        return "错误：无法读取数据文件"

    if col_name not in df_csv.columns:
        return "错误，列名不存在"

    if df_csv[col_name].dtype == 'object':
        return "该列是文本数据，无法绘制分布图"
    
    # 判断是分类数据还是连续数据
    if df_csv[col_name].nunique() <= 10:
        counts = df_csv[col_name].value_counts()
        colors = plt.cm.viridis([i / len(counts) for i in range(len(counts))])
        counts.plot(kind='bar', color=colors)
    else:
        df_csv[col_name].hist(color='steelblue', edgecolor='white')

    plt.title(f'{col_name} 列的数据分布')
    plt.xlabel(col_name)
    plt.ylabel('数量')

    file_name = "./pic/" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + "绘图.png"
    plt.savefig(file_name)
    plt.close()

    return f"列 {col_name} 的数据分布绘制完毕，已保存到 {file_name}。"

@tool
def train_model() -> str:
    """
    使用 titanic_cleaned.csv 数据文件训练一个分类模型来预测乘客是否存活。
    训练完成后会保存模型，并返回模型的准确率。
    """

    df_csv = _read_csv()
    if df_csv is None:
        return "错误：无法读取数据文件"

    # 特征列
    le_sex = LabelEncoder()
    df_csv['Sex'] = le_sex.fit_transform(df_csv['Sex'])
    joblib.dump(le_sex, './model/le_sex.pkl')

    le_cabin = LabelEncoder()
    df_csv['Cabin'] = le_cabin.fit_transform(df_csv['Cabin'])
    joblib.dump(le_cabin, './model/le_cabin.pkl')

    feature_columns = ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare', 'Sex', 'Cabin']

    # 训练数据集
    X = df_csv[feature_columns]
    y = df_csv['Survived']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 训练模型
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # 评估模型
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    # 保存模型
    joblib.dump(model, './model/titanic_model.pkl')

    return f"模型训练完成！测试集准确率：{accuracy:.2%}"

@tool
def predict(pclass: int, age: float, sibsp: int, parch: int, fare: float, sex: str, cabin: str) -> str:
    """
    根据乘客信息预测是否能在泰坦尼克号沉船事件中存活。

    Args:
        pclass: 船票登记（1=一等舱，2=二等舱，3=三等舱）
        age: 年龄
        sibsp: 同船的兄弟姐妹/配偶数量
        parch: 同船的父母/子女数量
        fare: 票价
        sex: 性别
        cabin: 船舱号
    """

    if not os.path.exists("./model/titanic_model.pkl"):
        return "错误：模型尚未训练，请先使用 train_model 工具训练模型。"

    if not os.path.exists("./model/le_sex.pkl") or not os.path.exists("./model/le_cabin.pkl"):
        return "错误：编码器模型缺失，请先使用 train_model 工具训练模型。"

    model = joblib.load("./model/titanic_model.pkl")

    # 编码sex和cabin
    le_sex = joblib.load("./model/le_sex.pkl")
    try:
        sex_encoded = le_sex.transform([sex])[0]
    except ValueError:
        return f"错误：性别 {sex} 无效，请使用'male'或者'female'。"

    le_cabin = joblib.load("./model/le_cabin.pkl")
    try:
        cabin_encoded = le_cabin.transform([cabin])[0]
    except ValueError:
        return f"错误：船舱号 {cabin} 在训练数据中不存在，请验证该数据是否真实有效。"

    # 构造特征
    input_data = pd.DataFrame(
        [[pclass, age, sibsp, parch, fare, sex_encoded, cabin_encoded]],
        columns=['Pclass', 'Age', 'SibSp', 'Parch', 'Fare', 'Sex', 'Cabin']
    )

    # 预测
    prediction = model.predict(input_data)[0]
    if prediction == 1:
        return f"预测结果：乘客可能存活。（{pclass}等舱，{age}岁，{sex}）"
    else:
        return f"预测结果：乘客可能无法存活。（{pclass}等舱，{age}岁，{sex}）"