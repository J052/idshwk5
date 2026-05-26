import math
import re
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

# ========== 特征提取 ==========
def entropy(s):
    if not s:
        return 0
    prob = [float(s.count(c)) / len(s) for c in set(s)]
    return -sum(p * math.log(p) / math.log(2.0) for p in prob)

def extract_features(domain):
    # 取主域名部分（去掉顶级域）
    parts = domain.split('.')
    if len(parts) >= 2:
        main = '.'.join(parts[:-1])
    else:
        main = domain
    if not main:
        return [0]*9

    length = len(main)
    digit_ratio = sum(c.isdigit() for c in main) / length
    vowel_ratio = sum(c in 'aeiou' for c in main.lower()) / length
    unique_ratio = len(set(main)) / length
    ent = entropy(main)
    subdomain_levels = domain.count('.')
    starts_with_digit = 1 if main[0].isdigit() else 0

    max_consecutive_digits = 0
    cur = 0
    for ch in main:
        if ch.isdigit():
            cur += 1
            max_consecutive_digits = max(max_consecutive_digits, cur)
        else:
            cur = 0

    hyphen_count = main.count('-')
    return [length, digit_ratio, vowel_ratio, unique_ratio, ent,
            subdomain_levels, starts_with_digit, max_consecutive_digits, hyphen_count]

def load_train(filepath):
    domains, labels = [], []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or ',' not in line:
                continue
            d, lbl = line.split(',', 1)
            domains.append(d)
            labels.append(1 if lbl == 'dga' else 0)
    return domains, labels

def load_test(filepath):
    domains = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                domains.append(line)
    return domains

def main():
    print("加载训练数据...")
    train_domains, y_train = load_train('train.txt')
    print(f"训练样本数: {len(train_domains)}")
    X_train = [extract_features(d) for d in train_domains]

    print("训练随机森林...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    # 5折交叉验证评估（可选，仅显示模型性能）
    scores = cross_val_score(clf, X_train, y_train, cv=5, scoring='accuracy')
    print(f"5折交叉验证准确率: {scores.mean():.4f} (+/- {scores.std():.4f})")

    print("加载测试数据...")
    test_domains = load_test('test.txt')
    print(f"测试样本数: {len(test_domains)}")
    X_test = [extract_features(d) for d in test_domains]

    print("预测并写入 result.txt ...")
    y_pred = clf.predict(X_test)
    with open('result.txt', 'w', encoding='utf-8') as f:
        for domain, pred in zip(test_domains, y_pred):
            label = 'dga' if pred == 1 else 'notdga'
            f.write(f"{domain},{label}\n")

    print("完成！")

if __name__ == '__main__':
    main()