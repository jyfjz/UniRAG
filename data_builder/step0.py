import json
import os
import re

from component import step0_1_0, step2_0, step2_1, step3_1, step3_3
from tools import read_jsonl_to_list, reset_jsonl_file, read_text_file, append_dict_to_jsonl

filename = "fiction_1"

# 大段落分析：首段分析
PROMPT_TEMPLATE_1 = step0_1_0.PROMPT_TEMPLATE_1

# 大段落分析，其他段分析
PROMPT_TEMPLATE_2 = step0_1_0.PROMPT_TEMPLATE_2

# 小段落抽取
PROMPT_TEMPLATE_3 = step0_1_0.PROMPT_TEMPLATE_3

# 合并
PROMPT_TEMPLATE_S = step2_0.PROMPT_TEMPLATE_S

# 合并检查
PROMPT_TEMPLATE_MERGE_CHECK = step2_1.PROMPT_TEMPLATE

# group合并
PROMPT_TEMPLATE_GROUP = step3_1.MERGE_PROMPT

# global合并
PROMPT_TEMPLATE_GLOBAL = step3_3.MERGE_PROMPT


def create_dataset_0():
    text_analysis_list = read_jsonl_to_list("Data/" + filename + "/" + filename + "_text_analysis.jsonl")
    ex_list = read_jsonl_to_list("Data/" + filename + "/" + filename + "_EX.jsonl")
    merge_final_list = read_jsonl_to_list("Data/" + filename + "/" + filename + "_final_merge.jsonl")
    merge_list = read_jsonl_to_list("Data/" + filename + "/" + filename + "_merge.jsonl")
    group_list = read_jsonl_to_list("Data/" + filename + "/" + filename + "_group_fusion_temp.jsonl")
    group_ans_list = read_jsonl_to_list("Data/" + filename + "/" + filename + "_group_fusion.jsonl")
    before_global_list = read_jsonl_to_list("Data/" + filename + "/" + filename + "_group_before_global.jsonl")
    after_global_list = read_jsonl_to_list("Data/" + filename + "/" + filename + "_group_after_global.jsonl")

    # 检查DATA_SET目录下是否存在step0_train.jsonl文件
    if os.path.exists("DATA_SET/step0_train.jsonl"):
        reset_jsonl_file("DATA_SET/step0_train.jsonl")

    if os.path.exists("DATA_SET/step1_train.jsonl"):
        reset_jsonl_file("DATA_SET/step1_train.jsonl")

    if os.path.exists("DATA_SET/step2_train.jsonl"):
        reset_jsonl_file("DATA_SET/step2_train.jsonl")

    if os.path.exists("DATA_SET/step2_1train.jsonl"):
        reset_jsonl_file("DATA_SET/step2_1train.jsonl")

    if os.path.exists("DATA_SET/step3_1train.jsonl"):
        reset_jsonl_file("DATA_SET/step3_1train.jsonl")

    if os.path.exists("DATA_SET/step3_2train.jsonl"):
        reset_jsonl_file("DATA_SET/step3_2train.jsonl")

    for each in text_analysis_list:
        entry = {}
        if each["index"] == 1:
            segment = read_text_file("Data/Chunks/" + filename + "_Large/chunk_001.txt")
            q = PROMPT_TEMPLATE_1.format(segment=segment)
            v = json.dumps(each["result"], ensure_ascii=False)
            entry["input"] = q
            entry["output"] = v
            append_dict_to_jsonl("DATA_SET/step0_train.jsonl", entry)
        else:
            index = each["index"]
            segment = read_text_file("Data/Chunks/" + filename + "_Large/chunk_" + str(index).zfill(3) + ".txt")
            summary = text_analysis_list[index - 1]["result"]["Summary"]
            SeedTags_General = text_analysis_list[index - 1]["result"]["SeedTags-General"]
            SeedTags_Core = text_analysis_list[index - 1]["result"]["SeedTags-Core"]
            previous_tags = str(SeedTags_General) + "\n" + str(SeedTags_Core)
            q = PROMPT_TEMPLATE_2.format(segment=segment, summary=summary, previous_tags=previous_tags, i=index)
            v = json.dumps(each["result"], ensure_ascii=False)
            entry["input"] = q
            entry["output"] = v
            append_dict_to_jsonl("DATA_SET/step0_train.jsonl", entry)

    for each in ex_list:
        entry = {}
        text = read_text_file("Data/Chunks/" + filename + "_Small/"+filename+"_" + str(each["index_L"]).zfill(3) + "_" + str(each["index_S"]).zfill(3) + ".txt")
        summary = text_analysis_list[each["index_L"] - 1]["result"]["Summary"]
        advice1 = str(text_analysis_list[each["index_L"] - 1]["result"]["SeedTags-General"])
        advice2 = str(text_analysis_list[each["index_L"] - 1]["result"]["SeedTags-Core"])
        advice = advice1 + "\n" +advice2
        q = PROMPT_TEMPLATE_3.format(input_text=text, summary=summary, advice=advice)
        v = json.dumps(each["EX"], ensure_ascii=False)
        entry["input"] = q
        entry["output"] = v
        append_dict_to_jsonl("DATA_SET/step0_1_train.jsonl", entry)

    for each in ex_list:

        # 如果each是最后一个元素则跳过
        index = each["index"]
        if index == len(ex_list):
            continue

        entry = {}
        entities_A = ex_list[index - 1]
        entities_B = ex_list[index]
        groupA = []
        groupB = []
        for item in entities_A["EX"]:
            if "entity" in item:
                inner_index = item["inner_index"]
                new_key = f"A{inner_index}"
                new_item = {new_key: item["entity"]}
                groupA.append(new_item)

        for item in entities_B["EX"]:
            if "entity" in item:
                inner_index = item["inner_index"]
                new_key = f"B{inner_index}"
                new_item = {new_key: item["entity"]}
                groupB.append(new_item)

        chunkA = read_text_file("Data/Chunks/" + filename + "_Small/"+filename+"_" + str(entities_A["index_L"]).zfill(3) + "_" + str(entities_A["index_S"]).zfill(3) + ".txt")
        chunkB = read_text_file("Data/Chunks/" + filename + "_Small/"+filename+"_" + str(entities_B["index_L"]).zfill(3) + "_" + str(entities_B["index_S"]).zfill(3) + ".txt")

        data = {
            "entities1": groupA,
            "entities2": groupB,
            "text": chunkA + chunkB
        }

        q = PROMPT_TEMPLATE_S.format(**data)

        merge_result = []

        f_merge = merge_final_list[index - 1]
        original_merge = merge_list[index - 1]["Merge"]
        for m in f_merge["Merge"]:
            index_A = m[0]["inner_index"]
            index_B = m[1]["inner_index"]

            # 在original_merge中找kv对应的reason
            for item in original_merge:
                if "A"+str(index_A) in item and item["A"+str(index_A)] == "B"+str(index_B):
                    reason = item["reason"]
                    merge_result.append(item)
                    break

        v = json.dumps(merge_result, ensure_ascii=False)

        entry["input"] = q
        entry["output"] = v
        append_dict_to_jsonl("DATA_SET/step2_train.jsonl", entry)
    for each in merge_list:
        index = each["index"]
        entities_A = ex_list[index - 1]
        entities_B = ex_list[index]
        merge_entities = each["Merge"]
        if len(merge_entities) == 0:
            continue

        chunkA = read_text_file("Data/Chunks/" + filename + "_Small/"+filename+"_" + str(entities_A["index_L"]).zfill(3) + "_" + str(entities_A["index_S"]).zfill(3) + ".txt")
        chunkB = read_text_file("Data/Chunks/" + filename + "_Small/"+filename+"_" + str(entities_B["index_L"]).zfill(3) + "_" + str(entities_B["index_S"]).zfill(3) + ".txt")


        ab_pairs = []
        for item in merge_entities:
            for key, value in item.items():
                if key.startswith('A') and value.startswith('B'):
                    a_num = int(re.search(r'\d+', key).group())
                    b_num = int(re.search(r'\d+', value).group())
                    if a_num <= len(entities_A['EX']) and 'entity' in entities_A['EX'][a_num - 1] and b_num <= len(entities_B['EX']) and 'entity' in entities_B['EX'][b_num - 1]:
                        ab_pairs.append([a_num, b_num])
        exA = ex_list[index - 1]["EX"]
        exB = ex_list[index]["EX"]
        same_entities = []
        for pair in ab_pairs:
            a = exA[pair[0] - 1]
            b = exB[pair[1] - 1]
            same_entities.append([a, b])

        merge_f = merge_final_list[index - 1]

        for item in same_entities:
            # 检查item[0]["entity"] 和 item[1]["entity"] 是否存在
            if 'entity' not in item[0] or 'entity' not in item[1]:
                print("不存在！！")
                print(index)
                print(same_entities)
                continue
            data = {
                "entity1": item[0]["entity"],
                "entity2": item[1]["entity"],
                "text": chunkA+chunkB
            }
            q = PROMPT_TEMPLATE_MERGE_CHECK.format(**data)
            v = json.dumps({"result": "NO"}, ensure_ascii=False)
            for pair in merge_f["Merge"]:
                if pair == item:
                    v = json.dumps({"result": "YES"}, ensure_ascii=False)
                    break
            entry = {"input": q, "output": v}
            append_dict_to_jsonl("DATA_SET/step2_1train.jsonl", entry)

    for group in group_list:
        group = group["group"]
        entity_name = []
        description_list = []
        source_index = []
        for entity in group:
            # 如果名称没有出现过则加入列表
            name = entity["n"]["name"]
            if name not in entity_name:
                entity_name.append(name)
            description_list.append({"description": entity["n"]["description"], "index": entity["n"]["source_index"]})
            source_index.append(entity["n"]["source_index"])

        # 把description_list 按照index排序
        description_list.sort(key=lambda x: x["index"])
        description_input = ""
        for description in description_list:
            description_input += f"{description['description']}————From part {description['index']} of the original article\n"
        q = PROMPT_TEMPLATE_GROUP.format(entity_name=str(entity_name), description_list=description_input)
        id = group[0]["n"]["group_id"]
        desc = ""
        for ans in group_ans_list:
            if ans["group_id"] == id:
                desc = ans["description"]
                break

        if desc == "":
            print("一定是哪里出错了！")

        v = desc
        entry = {"input": q, "output": v}
        append_dict_to_jsonl("DATA_SET/step3_1train.jsonl", entry)


    for g in before_global_list:
        if len(g) <= 1: continue
        entity_name = []
        description_list = ""
        for group in g:
            entity_name += group["group_name_list"]
            description_list += group["description"] + "————From part " + str(
                group["source_index"]) + "of the original article \n"

        entity_name = list(set(entity_name))

        q = PROMPT_TEMPLATE_GLOBAL.format(entity_name=str(entity_name), description_list=str(description_list))
        group_id = g[0]["group_id"]
        v = ""
        for ans in after_global_list:
            for id in ans["group_ids"]:
                if id == group_id:
                    v = ans["global_description"]
                    break
        if v == "":
            print("一定是哪里出错了！")

        entry = {"input": q, "output": v}
        append_dict_to_jsonl("DATA_SET/step3_2train.jsonl", entry)










