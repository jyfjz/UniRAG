import os

from tools import read_jsonl_to_list, write_text_file, write_jsonl_file


def analysis(filename):

    # 获取文件名前缀
    filename = os.path.splitext(os.path.basename(filename))[0]

    data_list = read_jsonl_to_list(filename+".jsonl")


    index = 1

    os.mkdir(f"{filename}")

    for each in data_list:
        text_name = f"{filename}/{filename}_{index}.txt"
        context = each.pop("context", None)
        if context is None:
            continue
        write_text_file(text_name, context)
        index += 1

    new_filename = f"{filename}_lite.jsonl"
    write_jsonl_file(new_filename, data_list)


if __name__ == '__main__':

    # 遍历当前文件夹下的所有JSONL文件
    for filename in os.listdir("."):
        if filename.endswith(".jsonl"):
            analysis(filename)