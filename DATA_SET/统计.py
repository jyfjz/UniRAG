import random

from tools import read_jsonl_to_list, write_jsonl_file

# 设置随机种子保证可复现
random.seed(42)

# 读取所有数据集
datasets = {
    "step0_1_train": read_jsonl_to_list("step0_1_train.jsonl"),
    "step0_train": read_jsonl_to_list("step0_train.jsonl"),
    "step2_1train": read_jsonl_to_list("step2_1train.jsonl"),
    "step2_train": read_jsonl_to_list("step2_train.jsonl"),
    "step3_1train": read_jsonl_to_list("step3_1train.jsonl"),
    "step3_2train": read_jsonl_to_list("step3_2train.jsonl"),
}

# 初始化训练集和测试集
final_train = []
final_test = []

print("数据集划分详情：")
for name, data in datasets.items():
    # 打乱数据
    random.shuffle(data)
    total = len(data)

    # 计算测试集大小（至少1条）
    test_size = max(1, int(total * 0.10))
    train_size = total - test_size

    # 划分数据
    train_part = data[:train_size]
    test_part = data[train_size:]

    # 合并到总数据集
    final_train.extend(train_part)
    final_test.extend(test_part)

    print(f"{name}（总数：{total}）-> 训练集：{len(train_part)}，测试集：{len(test_part)}")

# 保存文件
write_jsonl_file("train.jsonl", final_train)
write_jsonl_file("test.jsonl", final_test)

print(f"\n最终统计：训练集 {len(final_train)} 条，测试集 {len(final_test)} 条")