import datetime
import json
import os
import yaml  # 确保已安装 PyYAML: pip install pyyaml
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys

# --- 从我们创建的工具模块中导入 ---
# 假设这些文件位于项目相应目录
from utils.path_manager import PathManager
from tools import read_jsonl_to_list, append_dict_to_jsonl, count_files, extract_json, reset_jsonl_file, count_lines
from llm_core import call_LLM
from config.logger_config import setup_logger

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


def load_config(config_path='config.yaml'):
    """
    从 YAML 文件加载配置。
    这是一个健壮的加载器，能处理文件不存在或格式错误的情况。
    """
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_root not in sys.path:
        sys.path.append(project_root)
    config_path = os.path.join(project_root, config_path)

    try:
        with open(config_path, 'r', encoding='utf-8') as file:
            return yaml.safe_load(file)
    except FileNotFoundError:
        print(f"错误：配置文件 '{config_path}' 未找到。程序将退出。")
        exit(1)
    except yaml.YAMLError as e:
        print(f"错误：解析配置文件 '{config_path}' 时出错: {e}。程序将退出。")
        exit(1)


# 读取JSONL文件，并按照index_L和index_S排序
def sort_jsonl_file(input_file_path, output_file_path):
    """读取JSONL文件，并按照index_L和index_S排序"""
    try:
        with open(input_file_path, 'r', encoding='utf-8') as file:
            lines = file.readlines()
            if not lines:
                return
            json_list = [json.loads(line) for line in lines]
            sorted_json_list = sorted(json_list, key=lambda x: (x.get('index_L', 0), x.get('index_S', 0)))

        with open(output_file_path, 'w', encoding='utf-8') as file:
            for json_obj in sorted_json_list:
                file.write(json.dumps(json_obj, ensure_ascii=False) + '\n')
    except FileNotFoundError:
        # 如果文件在排序时还不存在，这不是一个致命错误，可以忽略
        pass
    except Exception as e:
        print(f"排序文件 {input_file_path} 时出错: {e}")


def count_txt_files(folder_path):
    """计算文件数量"""
    if not os.path.isdir(folder_path):
        return 0
    return sum(1 for filename in os.listdir(folder_path) if filename.endswith(".txt"))


def analyze_text_large(paths: PathManager, config: dict, logger):
    """分析大文本块"""
    llm_config = config['llm']
    total_index = count_files(paths.large_chunks_dir)
    if total_index == 0:
        logger.warning(f"目录 {paths.large_chunks_dir} 中没有找到大文本块文件，跳过分析。")
        return

    # --- 处理第一个大文本块 ---
    with open(paths.get_large_chunk_path(1), "r", encoding="utf-8") as f:
        text1 = f.read()

    input_text1 = PROMPT_TEMPLATE_1.format(segment=text1)
    logger.info(f"开始分析 '{paths.textname}' 的第一个大文本块...")

    ans_1 = call_LLM(
        prompt=input_text1,
        LLM_type=llm_config['type'],
        json_output=llm_config['json_mode'],
        model_name=llm_config['model_name'],
        logger=logger
    )  # 假设 call_LLM 已更新，能处理重试和JSON解析
    print(ans_1)
    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = {
        "timestamp": current_time,
        "filename": paths.textname,
        "index": 1,
        "result": ans_1
    }
    append_dict_to_jsonl(paths.text_analysis_file, log_entry)

    summary = ans_1.get("Summary", "")
    previous_tags = str(ans_1.get("SeedTags-General", [])) + "\n" + str(ans_1.get("SeedTags-Core", []))

    # --- 循环处理剩余的大文本块 ---
    for index in range(2, total_index + 1):
        with open(paths.get_large_chunk_path(index), "r", encoding="utf-8") as f:
            text = f.read()

        input_text = PROMPT_TEMPLATE_2.format(segment=text, summary=summary, previous_tags=previous_tags, i=index)
        logger.info(f"正在处理 '{paths.textname}' 的第 {index}/{total_index} 个大文本块...")

        ans = call_LLM(
            prompt=input_text,
            LLM_type=llm_config['type'],
            json_output=llm_config['json_mode'],
            model_name=llm_config['model_name'],
            logger=logger
        )

        summary = ans.get("Summary", "")
        previous_tags = str(ans.get("SeedTags-General", [])) + "\n" + str(ans.get("SeedTags-Core", []))
        log_entry = {
            "timestamp": current_time,
            "filename": paths.textname,
            "index": index,
            "result": ans
        }
        append_dict_to_jsonl(paths.text_analysis_file, log_entry)
        logger.info(f"第 {index}/{total_index} 个大文本块处理完成。")


def process_chunks(paths: PathManager, config: dict, exd_list: list, analysis_list: list, index_L: int, index_S: int,
                   logger):
    """处理单个小文本块"""
    if any(item.get("index_L") == index_L and item.get("index_S") == index_S for item in exd_list):
        logger.debug(f"跳过已处理的块: L={index_L}, S={index_S}")
        return

    logger.info(f"开始处理块: L={index_L}, S={index_S}")
    llm_config = config['llm']

    with open(paths.get_small_chunk_path(index_L, index_S), "r", encoding="utf-8") as f:
        text = f.read()

    analysis_data = analysis_list[index_L - 1]["result"]
    summary = analysis_data.get("Summary", "")
    advice1 = str(analysis_data.get("SeedTags-General", []))
    advice2 = str(analysis_data.get("SeedTags-Core", []))
    advice = advice1 + "\n" + advice2

    input_text = PROMPT_TEMPLATE_3.format(input_text=text, summary=summary, advice=advice)

    ans = call_LLM(
        prompt=input_text,
        LLM_type=llm_config['type'],
        model_name=llm_config['model_name'],
        json_output=llm_config['json_mode'],
        logger=logger
    )

    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = {
        "timestamp": current_time,
        "filename": paths.textname,
        "index_L": index_L,
        "index_S": index_S,
        "result": ans
    }
    append_dict_to_jsonl(paths.extract_result_file, log_entry)
    logger.info(f"完成处理块: L={index_L}, S={index_S}")


def analyze_text_small(paths: PathManager, config: dict, analysis_list: list, index_L: int, logger):
    """使用线程池并行处理属于一个大块的所有小文本块"""
    workers = config['processing']['workers']
    prefix = f'{paths.textname}_{index_L:04d}'
    small_chunks_num = sum(1 for f in os.listdir(paths.small_chunks_dir) if f.startswith(prefix) and f.endswith('.txt'))

    if small_chunks_num == 0:
        return

    exd_list = read_jsonl_to_list(paths.extract_result_file)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(process_chunks, paths, config, exd_list, analysis_list, index_L, i, logger): (index_L, i)
            for i in range(1, small_chunks_num + 1)
        }

        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                chunk_id = futures[future]
                logger.error(f"处理块 L={chunk_id[0]}, S={chunk_id[1]} 时发生严重错误: {e}")


# def analyze(paths: PathManager, analysis_list, index, LLM_type, model_name, json_mode, workers, logger):
#     """包装器"""
#     with ThreadPoolExecutor(max_workers=3) as executor:
#         futures = [
#             executor.submit(analyze_text_small, paths, LLM_type, model_name, json_mode, analysis_list, i, workers, logger)
#             for i in range(1, index + 1)
#         ]
#         for future in as_completed(futures):
#             future.result()  # 确保捕获异常


def main(textname: str):
    """主执行函数"""
    # 加载配置
    config = load_config()
    paths = PathManager(config, textname=textname)

    # 初始化日志记录器
    # 设置日志记录器, 日志文件的路径现在完全由配置文件驱动
    logger = setup_logger(paths.log_dir)

    logger.info("=" * 50)
    logger.info(f"开始为文本 '{textname}' 执行新的处理任务")
    logger.info(f"配置加载成功: LLM 类型: {config['llm']['type']}, 模型: {config['llm']['model_name']}")

    # 初始化路径管理器
    logger.info(f"路径管理器初始化完成。数据将存储在: {paths.data_filename_dir}")

    # 4. 检查并执行大文本分析
    if not paths.text_analysis_file.exists() or paths.text_analysis_file.stat().st_size == 0:
        logger.info(f"分析文件不存在或为空，开始进行大文本分析...")
        analyze_text_large(paths, config, logger)
    else:
        logger.info(f"分析文件已存在，跳过大文本分析。")

    # 检查并准备小文本分析
    if not paths.extract_result_file.exists():
        logger.info(f"抽取结果文件不存在，将创建新文件。")
        reset_jsonl_file(paths.extract_result_file)

    # 循环进行小文本分析
    analysis_list = read_jsonl_to_list(paths.text_analysis_file)
    if not analysis_list:
        logger.error("大文本分析结果为空，无法进行小文本分析。程序终止。")
        return

    total_large_chunks = len(analysis_list)

    while True:
        # 计算总任务数和已完成数
        total_small_chunks = count_files(paths.small_chunks_dir)
        completed_small_chunks = count_lines(paths.extract_result_file)

        if completed_small_chunks >= total_small_chunks:
            logger.info(f"所有 {total_small_chunks} 个小文本块均已处理。任务完成。")
            break

        logger.info(f"小文本块处理进度: {completed_small_chunks}/{total_small_chunks}")

        # 使用线程池并行处理不同的大文本块
        with ThreadPoolExecutor(max_workers=config['processing']['analyze_workers']) as executor:
            futures = [
                executor.submit(analyze_text_small, paths, config, analysis_list, i, logger)
                for i in range(1, total_large_chunks + 1)
            ]
            # 等待这一轮所有任务完成
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    logger.critical(f"analyze_text_small 并行执行时发生未知严重错误: {e}")

        # 每次大循环后对结果文件进行排序，确保断点续传的准确性
        logger.info("一轮处理完成，正在对结果文件进行排序...")
        sort_jsonl_file(paths.extract_result_file, paths.extract_result_file)

    logger.info(f"'{textname}' 的所有处理流程结束。")
    logger.info("=" * 50 + "\n")


    # while count_exd < count_all:
    #     logger.info(f"文段分析进度： {count_exd}/{count_all}")
    #     analyze(textname, analysis_list, index, LLM_type, model_name, json_mode=json_mode, workers=workers,
    #             logger=logger)
    #     analysis_list = read_jsonl_to_list(f"Data/{textname}/{textname}_text_analysis.jsonl")
    #     index = len(analysis_list)
    #     count_exd = count_lines(f"Data/{textname}/{textname}_extract_result.jsonl")
    #     sort_jsonl_file(f"Data/{textname}/{textname}_extract_result.jsonl",
    #                     f"Data/{textname}/{textname}_extract_result.jsonl")
    #
    # logger.info(f"抽取完毕")
    #
    # sort_jsonl_file(f"Data/{textname}/{textname}_extract_result.jsonl",
    #                 f"Data/{textname}/{textname}_extract_result.jsonl")


if __name__ == '__main__':
    # 现在，我们只需要在这里指定要处理的文本名称
    # 所有其他参数都来自 config.yaml
    text_to_process = "ydt"
    main(text_to_process)
