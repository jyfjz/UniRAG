import json
import random  # 导入random模块
from tools import read_jsonl_to_list


def json_to_markdown(json_data):
    markdown = ""

    # 提取查询
    query = json_data.get("query", "")
    markdown += f"# {query}\n\n"

    # 获取所有模型名称（排除query）
    models = [model for model in json_data.keys() if model != 'query']
    # 打乱顺序
    random.shuffle(models)

    # 遍历打乱后的模型顺序
    for model in models:
        responses = json_data[model]
        markdown += f"## {model}\n\n"
        markdown += f"```\n{responses}\n```\n\n"

    return markdown

if __name__ == '__main__':
    list = read_jsonl_to_list("QA_result.jsonl")

    for i in list:
        markdown = json_to_markdown(i)
        with open(f"QA_result.md", "a", encoding="utf-8") as f:
            f.write(markdown)
            f.write("\n")