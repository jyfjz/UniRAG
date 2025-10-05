import pprint
from concurrent.futures import ThreadPoolExecutor

from BenchMark.LightRAG.lightrag_siliconcloud_demo import get_l
from Comparator import compare_answers_2
from QA import QA1
from tools import read_jsonl_to_list, write_jsonl_file, reset_jsonl_file, append_dict_to_jsonl

DATASET_INDEX = "BenchMark/UltraDomain/literature_lite.jsonl"
filename = "literature_2"

LENGTH = 98346

datas = read_jsonl_to_list(DATASET_INDEX)

new_data = []

for data in datas:
    if "length" in data and data["length"] == LENGTH:
        ans = ""
        for e in data["answers"]:
            ans += e + "\n"
        entry = {"query": data["input"], "standard_answer": ans}
        new_data.append(entry)

final_eva = []

eva_name = "Eva" + filename + ".jsonl"
reset_jsonl_file(eva_name)

for data in new_data:

    with ThreadPoolExecutor(max_workers=2) as executor:
        # 提交两个并行任务
        u1 = executor.submit(QA1, data["query"], filename, "Silicon", "Pro/deepseek-ai/DeepSeek-V3", 40)
        l1 = executor.submit(get_l, data["query"])

        # 获取结果（会阻塞直到任务完成）
        u = u1.result()
        l = l1.result()

    res = compare_answers_2(u, l)
    entry = {"query": data["query"], "standard_answer": data["standard_answer"], "u": u, "l": l, "res": res}
    append_dict_to_jsonl(eva_name, entry)


# write_jsonl_file("Eva.jsonl", final_eva)



