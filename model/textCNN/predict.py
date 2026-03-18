import os
import csv
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import precision_score, classification_report, confusion_matrix
from collections import Counter
from bs4 import BeautifulSoup
import jieba
import re
import seaborn as sns
import matplotlib.pyplot as plt

# 配置文件
class Config:
    sequenceLength = 200  # 序列长度

config = Config()

# 加载词典和标签映射
with open("textCNN\word2idx.json", "r", encoding="utf-8") as f:
    word2idx = json.load(f)
with open("textCNN\label2idx.json", "r", encoding="utf-8") as f:
    label2idx = json.load(f)
idx2label = {value: key for key, value in label2idx.items()}

# 创建TensorFlow图和会话
graph = tf.Graph()
with graph.as_default():
    gpu_options = tf.compat.v1.GPUOptions(per_process_gpu_memory_fraction=0.333)
    session_conf = tf.compat.v1.ConfigProto(allow_soft_placement=True, log_device_placement=False,
                                            gpu_options=gpu_options)
    sess = tf.compat.v1.Session(config=session_conf)

    with sess.as_default():
        # 恢复模型
        checkpoint_file = tf.train.latest_checkpoint("./model/modelbest/")
        saver = tf.compat.v1.train.import_meta_graph("{}.meta".format(checkpoint_file))
        saver.restore(sess, checkpoint_file)

        # 获得需要喂给模型的参数，输出的结果依赖的输入值
        inputX = graph.get_operation_by_name("inputX").outputs[0]
        dropoutKeepProb = graph.get_operation_by_name("dropoutKeepProb").outputs[0]

        # 获得输出的结果
        predictions = graph.get_tensor_by_name("output/predictions:0")  # mode_structure中的定义

def _readData(filePath):
    """
    从tsv文件中读取数据集
    """
    df = pd.read_csv(filePath, sep='\t', encoding='utf-8')  # 读取文件，是两列的数据，第一列是review,第二列label
    labels = df["label"].tolist()
    reviews1 = df["text"].tolist()
    reviews = []
    for review in reviews1:
        beau = BeautifulSoup(review, 'html.parser')  # 指定解析器
        review = beau.get_text()  # 获取纯文本内容
        chinese_only = re.sub(r'[^\u4e00-\u9fff\s]', '', review)  # 保留中文字符和空格
        words = jieba.cut(chinese_only, cut_all=False)
        newreview = [word.lower() for word in words if word]
        reviews.append(newreview)
    return reviews, labels

def predict_x(x):
    """
    对单条文本进行预测
    """
    # x 的处理，变成模型能识别的向量xIds
    xIds = [word2idx.get(item, word2idx["UNK"]) for item in x]  # 返回x对应的向量
    if len(xIds) >= config.sequenceLength:  # xIds 句子单词个数是否超过了sequenceLength（200）
        xIds = xIds[:config.sequenceLength]
    else:
        xIds = xIds + [word2idx["PAD"]] * (config.sequenceLength - len(xIds))

    pred = sess.run(predictions, feed_dict={inputX: [xIds], dropoutKeepProb: 1.0})[0]
    pred = idx2label[pred]
    return pred

def Confusion_matrix(true, pred):
    """
    计算并可视化混淆矩阵
    """
    cm = confusion_matrix(true, pred)

    # 打印混淆矩阵
    print("Confusion Matrix:")
    print(cm)

    # 可视化混淆矩阵（使用seaborn）
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=list(label2idx.keys()),
                yticklabels=list(label2idx.keys()))
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()

if __name__ == '__main__':
    predcounts = []
    all_true = []  # 存储所有真实标签
    all_pred = []  # 存储所有预测标签

    for i in range(7):
        filepath = "./data/preddata/preddata5499/preddata{}.tsv".format(i)
        print("正在预测第{}个属性".format(i))
        reviews, labels_true = _readData(filepath)
        labels_pred = []

        # 转换真实标签为数字（假设原始标签是字符串如"VG"）
        true_ids = [label2idx[label] for label in labels_true]  # 新增

        for review in reviews:
            review_pred = predict_x(review)
            labels_pred.append(label2idx[review_pred])  # 转换为数字ID

        # 记录全局标签
        all_true.extend(true_ids)
        all_pred.extend(labels_pred)

        # 计算当前属性的精确率
        current_precision = precision_score(true_ids, labels_pred, average=None)  # 不平均
        print(f"属性{i}各类别精确率:")
        for label_id, prec in enumerate(current_precision):
            print(f"  {idx2label[label_id]}: {prec:.4f}")

        predcount = Counter(labels_pred)
        predcounts.append(predcount)

    # 计算全局精确率
    print("\n全局各类别精确率:")
    global_precision = precision_score(all_true, all_pred, average=None)
    for label_id, prec in enumerate(global_precision):
        print(f"  {idx2label[label_id]}: {prec:.4f}")

    # 输出完整分类报告（含精确率、召回率、F1值）
    print("\n完整分类报告:")
    print(classification_report(
        all_true, 
        all_pred, 
        target_names=list(label2idx.keys())  # 使用原始标签名称（如VG/MB等）
    ))

    # 可视化混淆矩阵
    Confusion_matrix(all_true, all_pred)