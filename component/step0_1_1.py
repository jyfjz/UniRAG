import datetime
import json
import os


from component.step0_1_0 import main0_1_0
from llm_core import call_LLM
from config.logger_config import setup_logger
from tools import write_jsonl_file, count_lines, read_jsonl_to_list, append_dict_to_jsonl, extract_json, reset_jsonl_file

from concurrent.futures import ThreadPoolExecutor


PROMPT_TEMPLATE_LOOP = '''### Objective ###
Given a summary of a text document, suggestions for knowledge graph construction, and a specific small portion of the original text, identify all entities of these types from the text and all relationships between the identified entities.

### Steps ###
1. Refer to the document summary and identify all entities in the specific small portion of the original text. For each identified entity, extract the following information:
   - entity_name: The name of the entity. If it is in English, use uppercase.
   - entity_type: Such as person, character, technology, organization, event, location, concept, etc. You can freely interpret this. 
   - entity_description: A comprehensive description of the entity's attributes and activities.
   Format each entity as JSON: {{"entity":{{"name":<entity_name>,"type":<entity_type>,"description":<entity_description>}}}}
   Note: In this step, you cannot extract entities from the document summary. The entities you extract must come from the small portion of the original text.

2. From the entities identified in Step 1, determine all pairs (source_entity, target_entity) that are "clearly related."
   For each related pair, extract the following information:
   - source_entity: The name of the source entity, consistent with Step 1.
   - target_entity: The name of the target entity, consistent with Step 1.
   - relationship_description: Explain why you think the source entity and target entity are related.
   - relationship_strength: A score indicating the strength of the relationship between entities (range 1-10).
   - relationship_keywords: One or more high-level keywords summarizing the overall nature of the relationship, listed as a list, focusing on concepts or themes rather than specific details.
   Format each relationship as JSON: {{"relationship":{{"source":<source_entity>,"target":<target_entity>,"description":<relationship_description>,"keywords":[<relationship_keywords>],"strength":<relationship_strength>}}}}

3. Identify high-level keywords that summarize the main concepts, themes, or topics of the entire article. These should capture the overall ideas presented in the document. List them in a list.
   Format the content-level keywords as JSON: {{"keywords":[<high_level_keywords>]}}

4. Return the output as a single list of all entities and relationships identified in Steps 1 and 2. The returned result should be integrated into a single JSON list.

5. Your output language needs to be consistent with the language of the content. Make sure the entities' name, type, description are consistent with the language of the given content, limited exclusively to either Simplified Chinese or English. If the document contains third-language content (e.g., Japanese), outputs must still adhere to the document's predominant language (Simplified Chinese/English) and never use a third language.


### Text Data ###
######################
Summary: {summary}
Knowledge Graph Construction Suggestions: Below are some labels or types for entity extraction, provided for inspiration only, not as mandatory requirements. The examples in parentheses describe the corresponding entities.
When performing entity extraction, it is preferable to categorize nodes under the following labels or types; if certain nodes do not fit into any of the listed categories, you may create new labels.
{advice}
A small portion of the original text: {input_text}

You do a extraction and get back the following JSON:
{previous_result}

It appears some entities or relationships may have still been missed. Add them below using the same format:
Your output JSON format is as follows:
[
    {{"MissingEntities": "YES"}}
    {{"entity":{{"name":<entity_name>,"type":<entity_type>,"description":<entity_description>}}}},
    {{"entity":{{"name":<entity_name>,"type":<entity_type>,"description":<entity_description>}}}},
    ······
    {{"relationship":{{"source":<source_entity>,"target":<target_entity>,"description":<relationship_description>,"keywords":[<relationship_keywords>],"strength":<relationship_strength>}}}},
    {{"relationship":{{"source":<source_entity>,"target":<target_entity>,"description":<relationship_description>,"keywords":[<relationship_keywords>],"strength":<relationship_strength>}}}},
    ······
]

If there is no entity or relationship that need to be add, please print like this:
[
    {{"MissingEntities": "NO"}}
]

Your output JSON:
'''


def validate_entity(entity):
    required_keys = {"name", "type", "description"}
    if not required_keys.issubset(entity.keys()):
        return False
    return True


def validate_relationship(relationship):
    required_keys = {"source", "target", "description", "keywords", "strength"}
    if not required_keys.issubset(relationship.keys()):
        return False
    if not isinstance(relationship["keywords"], list):
        return False
    return True


def validate_keywords(keywords):
    if not isinstance(keywords, list):
        return False
    return True

def ex_change(filename):
    extract_result = read_jsonl_to_list(f"Data/{filename}/{filename}_extract_result.jsonl")
    right = 0
    wrong = 0
    right_list = []
    for er in extract_result:
        json_str = er['result']
        # 判断json_str类型为str还是dict
        if isinstance(json_str, str):
            # 尝试解析json
            try:
                json_data = json.loads(json_str)
                right += 1
                er['result'] = json_data
                right_list.append(er)
            except json.JSONDecodeError:
                wrong += 1
                print(f"{filename} 文件中，存在错误 JSON 数据：\n{json_str}")
        else:
            # 如果是dict类型，则直接使用
            right += 1
            right_list.append(er)

    # 清空原jsonl文件
    reset_jsonl_file(f"Data/{filename}/{filename}_extract_result.jsonl")

    # 重新写入
    write_jsonl_file(f"Data/{filename}/{filename}_extract_result.jsonl", right_list)



    # 输出统计结果
    print(f"{filename} 文件中，正确解析的 JSON 数据数量为：{right} 错误的 JSON 数据数量为：{wrong}")

    print("清理和转换完毕")
    return right


def check_json_format(full_filename):
    extract_result = read_jsonl_to_list(full_filename)
    right = 0
    wrong = 0
    right_list = []
    for er in extract_result:
        flag = 0
        json_list = er['result']
        # 如果json_list不是列表则错误
        if not isinstance(json_list, list):
            wrong += 1
            print("json_list不是列表")
            print(json.dumps(er, ensure_ascii=False))

        else:
            for each in json_list:
                if "entity" in each:
                    if not validate_entity(each["entity"]):
                        flag = 1
                        print("结点出错：")
                        print(json.dumps(each, ensure_ascii=False))
                elif "relationship" in each:
                    if not validate_relationship(each["relationship"]):
                        flag = 1
                        print("关系出错：")
                        print(json.dumps(each, ensure_ascii=False))
                elif "keywords" in each:
                    if not validate_keywords(each["keywords"]):
                        flag = 1
                        print("关键词出错：")
                        print(json.dumps(each, ensure_ascii=False))
            if flag == 0:
                right += 1
                right_list.append(er)
            else:
                wrong += 1
    reset_jsonl_file(full_filename)
    write_jsonl_file(full_filename, right_list)
    print(f"{full_filename} 文件中，格式正确的数量为：{right} 错误的 JSON 数据数量为：{wrong}")
    print("格式检查完毕")
    return right


def sort_jsonl_file(input_file_path, output_file_path):
    # 读取文件并解析每一行为JSON对象
    with open(input_file_path, 'r', encoding='utf-8') as file:
        # 使用生成器表达式来加载每一行的JSON
        json_list = (json.loads(line) for line in file)

        # 按照index_L和index_S排序
        sorted_json_list = sorted(json_list, key=lambda x: (x['index_L'], x['index_S']))

    # 将排序后的JSON对象写入新的JSONL文件
    with open(output_file_path, 'w', encoding='utf-8') as file:
        for json_obj in sorted_json_list:
            # 将JSON对象转换为字符串并写入文件，每个对象占一行
            file.write(json.dumps(json_obj, ensure_ascii=False) + '\n')


def check_missing_each(textname, LLM_type, model_name, json_mode, analysis_list, ex_list, index, logger):

    er = ex_list[index - 1]
    result = er["result"]
    result_json_str = json.dumps(result, ensure_ascii=False)
    index_L = er["index_L"]
    index_S = er["index_S"]

    exp_list = read_jsonl_to_list(f"Data/{textname}/{textname}_extract_result_plus.jsonl")

    # 寻找exp_list中是否有index_L 和 index_S 相同的元素，如果有则跳过
    if any(item["index_L"] == index_L and item["index_S"] == index_S for item in exp_list):
        logger.info(f"Data/{textname}/{textname}_extract_result.jsonl 的第{index_L}部分context 第{index_S}段查漏补缺跳过")
        return

    with open(f"Data/Chunks/{textname}_Small/{textname}_{index_L:03d}_{index_S:03d}.txt", "r", encoding="utf-8") as f:
        text = f.read()
    summary = analysis_list[index_L - 1]["result"]["Summary"]
    advice1 = str(analysis_list[index_L - 1]["result"]["SeedTags-General"])
    advice2 = str(analysis_list[index_L - 1]["result"]["SeedTags-Core"])
    advice = advice1 + "\n" + advice2
    input_text = PROMPT_TEMPLATE_LOOP.format(input_text=text, previous_result=result_json_str, summary=summary, advice=advice)
    if json_mode:
        ans = call_LLM(prompt=input_text, LLM_type=LLM_type, model_name=model_name, json_output=True)
    else:
        ans = call_LLM(prompt=input_text, LLM_type=LLM_type, model_name=model_name)
        # print("原始响应:", ans)
        ans = extract_json(ans)
        # print("解析后的对象类型:", type(ans))
        ans = json.loads(ans)
    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = {
        "timestamp": current_time,
        "filename": textname,
        "index_L": index_L,
        "index_S": index_S,
        "result": ans
    }
    append_dict_to_jsonl(f"Data/{textname}/{textname}_extract_result_plus.jsonl", log_entry)
    logger.info(f"Data/{textname}/{textname}_extract_result_plus.jsonl 的第{index_L}部分context 第{index_S}段补充抽取完成")

def check_missing(filename, analysis_list, ex_list, index, LLM_type, model_name, json_mode, workers, logger):
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = []
        for i in range(1, index + 1):
            future = executor.submit(check_missing_each, filename, LLM_type=LLM_type,
                                     model_name=model_name, json_mode=json_mode,
                                     analysis_list=analysis_list, ex_list=ex_list, index=i, logger=logger)
            futures.append(future)

def main0_1(filename, LLM_type, model_name, json_mode, workers, logger):
    # 检查文件是否存在
    if os.path.exists(f"Data/{filename}/{filename}_extract_result_plus.jsonl"):
        print(f"文件 'Data/{filename}/{filename}_extract_result_plus.jsonl' 存在。")
    else:
        print(f"文件 'Data/{filename}/{filename}_text_extract_result_plus.jsonl' 不存在。开始构建。。。进行large分析")
        reset_jsonl_file(f"Data/{filename}/{filename}_extract_result_plus.jsonl")
        logger.info(f"进行抽取缺失补全")

    extract_result = read_jsonl_to_list(f"Data/{filename}/{filename}_extract_result.jsonl")
    index = len(extract_result)
    count_all = index
    count_exd = count_lines(f"Data/{filename}/{filename}_extract_result_plus.jsonl")

    while count_exd < count_all:
        logger.info(f"抽取进度： {count_exd}/{count_all}")

        analysis_list = read_jsonl_to_list(f"Data/{filename}/{filename}_text_analysis.jsonl")
        check_missing(filename, analysis_list, extract_result, index, LLM_type, model_name, json_mode, workers, logger)
        sort_jsonl_file(f"Data/{filename}/{filename}_extract_result_plus.jsonl", f"Data/{filename}/{filename}_extract_result_plus.jsonl")
        count_exd = count_lines(f"Data/{filename}/{filename}_extract_result_plus.jsonl")

    logger.info(f"扩展补全完毕")


# 合并补全
def merge_missing(filename, logger):
    ex_list = read_jsonl_to_list(f"Data/{filename}/{filename}_extract_result.jsonl")
    exp_list = read_jsonl_to_list(f"Data/{filename}/{filename}_extract_result_plus.jsonl")

    logger.info(f"开始合并补全，小段总数为：{len(ex_list)}")

    count_nodes = 0

    for i in range(1, len(ex_list) + 1):
        ex = ex_list[i - 1]
        exp = exp_list[i - 1]
        if ex["index_L"] == exp["index_L"] and ex["index_S"] == exp["index_S"]:
            for e in exp["result"]:
                if "MissingEntities" not in e and e not in ex["result"]:
                    ex["result"].append(e)
                    count_nodes += 1

    logger.info(f"合并补全完成，补全节点总数为：{count_nodes}")

    # ex写回文件
    write_jsonl_file(f"Data/{filename}/{filename}_extract_result.jsonl", ex_list)


    return 0


def main0_1_1(filename, LLM_type, model_name, json_mode, worker, logger):
    print("开始执行step-0-1-1-额外转换")

    ex_change(filename)

    ex_file = f"Data/{filename}/{filename}_extract_result.jsonl"

    count_all = count_lines(f"Data/{filename}/{filename}_extract_result.jsonl")
    count_processed = 0

    analysis_list = read_jsonl_to_list(f"Data/{filename}/{filename}_text_analysis.jsonl")

    while count_processed < count_all:
        print("正在修补错误。。。")
        count_processed = check_json_format(ex_file)
        if count_processed < count_all:
            main0_1_0(filename, LLM_type, model_name, json_mode, worker, logger)

    main0_1(filename, LLM_type, model_name, json_mode, worker, logger)

    exp_file = f"Data/{filename}/{filename}_extract_result_plus.jsonl"
    count_processed = 0
    while count_processed < count_all:
        count_processed = check_json_format(exp_file)
        if count_processed < count_all:
            main0_1(filename, LLM_type, model_name, json_mode, worker, logger)

    merge_missing(filename, logger)

if __name__ == '__main__':

    # LLM_type = "DeepSeek"  # TX  Silicon
    # model_name = "deepseek-chat" # deepseek-r1 Pro/deepseek-ai/DeepSeek-V3
    LLM_type = "Silicon"  # TX  Silicon
    model_name = "Pro/deepseek-ai/DeepSeek-V3"
    worker = 6
    json_mode = False
    filename = "music_8"
    # 日志文件路径
    log_file_path = 'UniRAG.log'
    # 设置日志记录器
    logger = setup_logger(log_file_path)
    main0_1_1(filename, LLM_type, model_name, json_mode, worker, logger)


