import json


def convert_jsonl(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as infile, \
            open(output_file, 'w', encoding='utf-8') as outfile:
        for line in infile:
            # 解析原始JSON对象
            original = json.loads(line.strip())

            # 构建符合要求的messages结构
            messages = []
            # 添加用户消息（必选）
            messages.append({
                "role": "user",
                "content": original['input']
            })
            # 添加助手回复（必选）
            messages.append({
                "role": "assistant",
                "content": original['output']
            })

            # 构建新的JSON对象
            new_entry = {
                "messages": messages
            }

            # 写入输出文件
            outfile.write(json.dumps(new_entry, ensure_ascii=False) + '\n')


if __name__ == "__main__":
    # 修改此处的文件路径
    convert_jsonl("test.jsonl", "ok_test.jsonl")
    convert_jsonl("train.jsonl", "ok_train.jsonl")