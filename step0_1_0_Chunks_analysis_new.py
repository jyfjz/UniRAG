import datetime
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from tools import read_jsonl_to_list, append_dict_to_jsonl, count_files, extract_json, reset_jsonl_file, count_lines
from llm_core import call_LLM
from config.logger_config import setup_logger

# 日志文件路径
log_file_path = 'UniRAG.log'
# 设置日志记录器
logger = setup_logger(log_file_path)

PROMPT_TEMPLATE_1 = """Now process the 1st segment of a document (length: ~20k tokens):

{segment}

# Core Task Requirements:
1. **Coherent Summary**: Generate a concise summary (100-150 words) that preserves key narrative/logical flow for seamless continuation.

2. **Seed Tag Generation** (Strict JSON format):
   - Propose two independent categories of semantic entity types:
     - **General Entity Types** (around 5):
       - Based on common-sense foundational entity categories. Use basic category names (e.g., Person/Organization/Location level).
       - Reflect domain characteristics through descriptions and examples
       - Each type should include:
         * TypeName: Basic entity category (e.g., Person/Event/Literary Work)
         * Description: A definition specifying the scope and boundaries of the type.
         * ExampleEntities: 2-3 most representative entities from the current text with brief context.
       - Filter criteria:
         * Example entities must have explicit references in the text (e.g., "United Nations" instead of a generic international organization).
     - **Core Concept Types** (around 5):
       - Represent abstract concepts that reflect the professional domain of the text.
       - Type names should reflect specific terminology of the discipline/industry.
       - Each type should include:
         * TypeName: A category name with domain-specific expertise.
         * Description: A clear definition of the concept's boundaries and distinctions from similar concepts.
         * ExampleEntities: 2-3 entities that embody domain-specific characteristics with brief context.
       - Filter criteria:
         * Exclude concepts that can be understood through common sense (e.g., "Meeting" should be upgraded to "Diplomatic Negotiation").
         * Examples must demonstrate the specific application of professional terminology in the text.

     
4. Ensure all output results (including summaries, seed tags with all their elements, and evolutionary guidance) strictly use the same language as the document text, limited exclusively to either Simplified Chinese or English. If the document contains third-language content (e.g., Japanese), outputs must still adhere to the document's predominant language (Simplified Chinese/English) and never use a third language.

Output in strict JSON format:
{{
  "Summary": "<Your summary>",
  "SeedTags-General": [
    {{
      "TypeName": "SpecificConceptType for general",
      "Description": "Clear definition with scope constraints",
      "ExampleEntities": ["EntityA (context)", "EntityB (context)"]
    }}
    // Additional types...
  ],
  "SeedTags-Core": [
    {{
      "TypeName": "SpecificConceptType for core",
      "Description": "Clear definition with scope constraints",
      "ExampleEntities": ["EntityA (context)", "EntityB (context)"]
    }}
    // Additional types...
  ]
}}
记住！如果原文是中文，你的摘要和种子标签名称描述等等都必须是中文！

Your final output JSON:"""

PROMPT_TEMPLATE_2 = """First, review the previous context summary: 

{summary}

Now process the {i}th segment of a document (length: ~20k tokens):

{segment}

# Core Task Requirements:
1. **Coherent Summary**: Generate a concise summary (100-150 words) that preserves key narrative/logical flow for seamless continuation.

2. **Seed Tag Generation** (Strict JSON format):
   - Propose two independent categories of semantic entity types:
     - **General Entity Types** (around 5):
       - Based on common-sense foundational entity categories. Use basic category names (e.g., Person/Organization/Location level).
       - Reflect domain characteristics through descriptions and examples
       - Each type should include:
         * TypeName: Basic entity category (e.g., Person/Event/Literary Work)
         * Description: A definition specifying the scope and boundaries of the type.
         * ExampleEntities: 2-3 most representative entities from the current text with brief context.
       - Filter criteria:
         * Example entities must have explicit references in the text (e.g., "United Nations" instead of a generic international organization).
     - **Core Concept Types** (around 5):
       - Represent abstract concepts that reflect the professional domain of the text.
       - Type names should reflect specific terminology of the discipline/industry.
       - Each type should include:
         * TypeName: A category name with domain-specific expertise.
         * Description: A clear definition of the concept's boundaries and distinctions from similar concepts.
         * ExampleEntities: 2-3 entities that embody domain-specific characteristics with brief context.
       - Filter criteria:
         * Exclude concepts that can be understood through common sense (e.g., "Meeting" should be upgraded to "Diplomatic Negotiation").
         * Examples must demonstrate the specific application of professional terminology in the text.
         
4. **Evolutionary Guidance**:
   - Compare with seed tags from the previous segment: 
   
   {previous_tags}
   
   - Identify:  
     * Which existing types should be retained (Keep the previous tags as much as possible, unless you decide you absolutely need a new one)
     * What new types need introduction based on current content
     
4. Ensure all output results (including summaries, seed tags with all their elements, and evolutionary guidance) strictly use the same language as the document text, limited exclusively to either Simplified Chinese or English. If the document contains third-language content (e.g., Japanese), outputs must still adhere to the document's predominant language (Simplified Chinese/English) and never use a third language.

Output in strict JSON format:
{{
  "Summary": "<Your summary>",
  "SeedTags-General": [
    {{
      "TypeName": "SpecificConceptType for general",
      "Description": "Clear definition with scope constraints",
      "ExampleEntities": ["EntityA (context)", "EntityB (context)"]
    }}
    // Additional types...
  ],
  "SeedTags-Core": [
    {{
      "TypeName": "SpecificConceptType for core",
      "Description": "Clear definition with scope constraints",
      "ExampleEntities": ["EntityA (context)", "EntityB (context)"]
    }}
    // Additional types...
  ],
  "EvolutionNotes": "<Brief rationale for tag changes>"
}}

Your final output JSON:"""

PROMPT_TEMPLATE_3 = '''### Objective ###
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

Your output JSON format is as follows:
[
    {{"entity":{{"name":<entity_name>,"type":<entity_type>,"description":<entity_description>}}}},
    {{"entity":{{"name":<entity_name>,"type":<entity_type>,"description":<entity_description>}}}},
    ······
    {{"relationship":{{"source":<source_entity>,"target":<target_entity>,"description":<relationship_description>,"keywords":[<relationship_keywords>],"strength":<relationship_strength>}}}},
    {{"relationship":{{"source":<source_entity>,"target":<target_entity>,"description":<relationship_description>,"keywords":[<relationship_keywords>],"strength":<relationship_strength>}}}},
    ······
    {{"keywords":[<high_level_keywords>]}}
]

Your final output JSON:
'''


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


# 读取JSONL文件，并按照index_L和index_S排序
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


def count_txt_files(folder_path):
    # 初始化计数器
    count = 0

    # 遍历文件夹中的所有文件
    for filename in os.listdir(folder_path):
        # 检查文件是否是txt文件
        if filename.endswith(".txt"):
            count += 1

    return count


def analyze_text_large(textname, LLM_type, model_name, json_mode=True):
    total_index = count_txt_files(f'Data/Chunks/{textname}_Large')
    with open(f"Data/Chunks/{textname}_Large/chunk_001.txt", "r", encoding="utf-8") as f:
        text1 = f.read()
    input_text1 = PROMPT_TEMPLATE_1.format(segment=text1)
    logger.info(f"{textname} Large Text Analysis Started")
    if json_mode:
        ans1 = call_LLM(prompt=input_text1, LLM_type=LLM_type, json_output=True, model_name=model_name)
    else:
        flag = 0
        while flag == 0:
            try:
                t = call_LLM(prompt=input_text1, LLM_type=LLM_type, json_output=False, model_name=model_name)
                t = extract_json(t)
                anst = json.loads(t)
                flag = 1
            except Exception as e:
                print(f"JSON 解析失败: {e}")
                anst = {}
        ans1 = anst
    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    # 存储时序列化为 JSON 字符串
    log_entry = {
        "timestamp": current_time,
        "filename": textname,
        "index": 1,
        "result": ans1  # 关键步骤：转为标准 JSON 字符串
    }
    with open(f"Data/{textname}/{textname}_text_analysis.jsonl", "a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    summary = ans1["Summary"]
    SeedTags_General = ans1["SeedTags-General"]
    SeedTags_Core = ans1["SeedTags-Core"]

    previous_tags = str(SeedTags_General) + "\n" + str(SeedTags_Core)

    for index in range(2, total_index + 1):
        with open(f"Data/Chunks/{textname}_Large/chunk_{index:03d}.txt", "r", encoding="utf-8") as f:
            text = f.read()
        input_text = PROMPT_TEMPLATE_2.format(segment=text, summary=summary, previous_tags=previous_tags, i=index)
        logger.info(f"Processing chunk {index}...")
        if json_mode:
            ans = call_LLM(prompt=input_text, LLM_type=LLM_type, json_output=True, model_name=model_name)
        else:
            flag = 0
            while flag == 0:
                try:
                    t = call_LLM(prompt=input_text, LLM_type=LLM_type, json_output=False, model_name=model_name)
                    t = extract_json(t)
                    ans = json.loads(t)
                    flag = 1
                except :
                    print("json格式错误，重新生成")
                    ans = {}


        summary = ans["Summary"]
        previous_tags = str(ans["SeedTags-General"]) + "\n" + str(ans["SeedTags-Core"])
        log_entry = {
            "timestamp": current_time,
            "filename": textname,
            "index": index,
            "result": ans
        }
        with open(f"Data/{textname}/{textname}_text_analysis.jsonl", "a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(log_entry, ensure_ascii=False) + "\n")


# TODO 还需要改进 不定项输入 以决定具体调用哪个LLM
def process_chunks(exd_list, textname, LLM_type, model_name, json_mode, analysis_list, index_L, index_S):
    # 寻找exd_list中是否有index_L 和 index_S 相同的元素，如果有则跳过
    if any(item["index_L"] == index_L and item["index_S"] == index_S for item in exd_list):
        logger.info(f"Data/{textname}/{textname}_extract_result.jsonl 的第{index_L}部分context 第{index_S}段抽取跳过")
        return

    logger.info(f"Data/{textname}/{textname}_extract_result.jsonl 的第{index_L}部分context 第{index_S}段抽取开始")
    with open(f"Data/Chunks/{textname}_Small/{textname}_{index_L:03d}_{index_S:03d}.txt", "r", encoding="utf-8") as f:
        text = f.read()
    summary = analysis_list[index_L - 1]["result"]["Summary"]
    advice1 = str(analysis_list[index_L - 1]["result"]["SeedTags-General"])
    advice2 = str(analysis_list[index_L - 1]["result"]["SeedTags-Core"])
    advice = advice1 + "\n" +advice2
    input_text = PROMPT_TEMPLATE_3.format(input_text=text, summary=summary, advice=advice)
    if json_mode:
        ans = call_LLM(prompt=input_text, LLM_type=LLM_type, model_name=model_name, json_output=True)
    else:
        ans = call_LLM(prompt=input_text, LLM_type=LLM_type, model_name=model_name)
        # print("原始响应:", ans)
        ans = extract_json(ans)
        # print("解析后的对象类型:", type(ans))
        ans = json.loads(ans)
        # print("序列化后的 JSON:", ans)
    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = {
        "timestamp": current_time,
        "filename": textname,
        "index_L": index_L,
        "index_S": index_S,
        "result": ans
    }
    append_dict_to_jsonl(f"Data/{textname}/{textname}_extract_result.jsonl", log_entry)

    # 写log
    logger.info(f"Data/{textname}/{textname}_extract_result.jsonl 的第{index_L}部分context 第{index_S}段抽取完成")


def analyze_text_small(textname, LLM_type, model_name, json_mode, analysis_list, index, works):
    small_chunks_num = count_files(f'Data/Chunks/{textname}_Small', f'{textname}_{index:03d}')

    # 已经重复抽取的就不抽取了，应对并发限制的无奈之举
    exd_list = read_jsonl_to_list(f"Data/{textname}/{textname}_extract_result.jsonl")
    with ThreadPoolExecutor(max_workers=works) as executor:
        futures = []
        for i in range(1, small_chunks_num + 1):
            future = executor.submit(process_chunks, exd_list, textname, LLM_type, json_mode=json_mode,
                                     model_name=model_name, analysis_list=analysis_list, index_L=index, index_S=i)
            futures.append(future)
        # 等待所有任务完成
        for future in as_completed(futures):
            try:
                future.result()  # 获取任务的返回结果
            except Exception as e:
                print(f"任务执行出错: {e}")


def analyze(filename, analysis_list, index, LLM_type, model_name, json_mode, workers):
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = []
        for i in range(1, index + 1):
            future = executor.submit(analyze_text_small, filename, LLM_type=LLM_type,
                                     model_name=model_name, json_mode=json_mode,
                                     analysis_list=analysis_list, index=i, works=2)
            futures.append(future)


def main0_0(textname, LLM_type, model_name, json_mode, workers):
    # TODO 修
    # 检查文件是否存在
    if os.path.exists(f"Data/{textname}/{textname}_text_analysis.jsonl"):
        print(f"文件 'Data/{textname}/{textname}_text_analysis.jsonl' 存在。")
    else:
        print(f"文件 'Data/{textname}/{textname}_text_analysis.jsonl' 不存在。开始构建。。。进行large分析")
        logger.info(f"进行初始分析 analyze_text_large")
        analyze_text_large(textname, LLM_type=LLM_type, model_name=model_name, json_mode=False)

    if os.path.exists(f"Data/{textname}/{textname}_extract_result.jsonl"):
        print(f"文件 'Data/{textname}/{textname}_extract_result.jsonl' 存在。")
    else:
        print(f"文件 'Data/{textname}/{textname}_extract_result.jsonl' 不存在。开始构建。。。进行small分析")
        reset_jsonl_file(f"Data/{textname}/{textname}_extract_result.jsonl")
        logger.info(f"进行结点抽取")

    analysis_list = read_jsonl_to_list(f"Data/{textname}/{textname}_text_analysis.jsonl")

    index = len(analysis_list)

    count_all = count_txt_files(f"Data/Chunks/{textname}_Small")
    count_exd = count_lines(f"Data/{textname}/{textname}_extract_result.jsonl")

    while count_exd < count_all:
        logger.info(f"文段分析进度： {count_exd}/{count_all}")
        analyze(textname, analysis_list, index, LLM_type, model_name, json_mode=json_mode, workers=workers)
        analysis_list = read_jsonl_to_list(f"Data/{textname}/{textname}_text_analysis.jsonl")
        index = len(analysis_list)
        count_exd = count_lines(f"Data/{textname}/{textname}_extract_result.jsonl")
        sort_jsonl_file(f"Data/{textname}/{textname}_extract_result.jsonl", f"Data/{textname}/{textname}_extract_result.jsonl")

    logger.info(f"抽取完毕")



if __name__ == '__main__':
    textname = "music_8"
    # LLM_type = "DeepSeek"  # TX  Silicon
    # model_name = "deepseek-reasoner"  # deepseek-r1 Pro/deepseek-ai/DeepSeek-V3
    LLM_type = "Silicon"  # TX  Silicon
    model_name = "Pro/deepseek-ai/DeepSeek-V3"  # deepseek-r1 Pro/deepseek-ai/DeepSeek-V3
    worker = 6
    json_mode = False

    main0_0(textname, LLM_type, model_name, json_mode, worker)
    sort_jsonl_file(f"Data/{textname}/{textname}_extract_result.jsonl",
    f"Data/{textname}/{textname}_extract_result.jsonl")






