import json

from llm_core import call_LLM, get_embedding, rerank
from config.logger_config import setup_logger
from tools import extract_json, search_chunks, truncate_list_by_token_size, \
    search_group, search_global, search_relation, count_list_tokens, truncate_list_by_token_size2, append_dict_to_jsonl, \
    write_jsonl_file

from concurrent.futures import ThreadPoolExecutor

# 日志文件路径
log_file_path = 'UniRAG.log'
# 设置日志记录器
logger = setup_logger(log_file_path)


PROMPT_KEYWORD= """---Role---

You are a helpful assistant tasked with identifying both high-level and low-level keywords in the user's query.

---Goal---

Given the query, list both high-level and low-level keywords. High-level keywords focus on overarching concepts or themes, while low-level keywords focus on specific entities, details, or concrete terms.
Your output language needs to be consistent with the language of the query.

---Instructions---

- Your output language needs to be consistent with the language of the query.
- Output the keywords in JSON format.
- The JSON should have two keys:
  - "high_level_keywords" for overarching concepts or themes.
  - "low_level_keywords" for specific entities or details.

######################
-Examples-
######################
Example 1:

Query: "How does international trade influence global economic stability?"
################
Output:
{{
  "high_level_keywords": ["International trade", "Global economic stability", "Economic impact"],
  "low_level_keywords": ["Trade agreements", "Tariffs", "Currency exchange", "Imports", "Exports"]
}}
#############################
Example 2:

Query: "What are the environmental consequences of deforestation on biodiversity?"
################
Output:
{{
  "high_level_keywords": ["Environmental consequences", "Deforestation", "Biodiversity loss"],
  "low_level_keywords": ["Species extinction", "Habitat destruction", "Carbon emissions", "Rainforest", "Ecosystem"]
}}
#############################
Example 3:

Query: "What is the role of education in reducing poverty?"
################
Output:
{{
  "high_level_keywords": ["Education", "Poverty reduction", "Socioeconomic development"],
  "low_level_keywords": ["School access", "Literacy rates", "Job training", "Income inequality"]
}}
#############################
-Real Data-
######################
Query: {query}
######################
Output:

"""

PROMPT_NAIVE = """---Role---

You are a helpful assistant responding to questions about documents provided.

---Goal---

Generate a response of the target length and format that responds to the user's question, summarizing all information in the input data tables appropriate for the response length and format, and incorporating any relevant general knowledge.
If you don't know the answer, just say so. Do not make anything up.
Do not include information where the supporting evidence for it is not provided.

---Target response length and format---

Multiple Paragraphs

---Documents---

{content_data}

Add sections and commentary to the response as appropriate for the length and format. Style the response in markdown.
Your output language needs to be consistent with the language of the query.

{query}
"""


PROMPT_GLOBAL = """---Role---

You are a helpful assistant responding to questions about data in the tables provided.


---Goal---

Generate a response of the target length and format that responds to the user's question, summarizing all information in the input data tables appropriate for the response length and format, and incorporating any relevant general knowledge.
If you don't know the answer, just say so. Do not make anything up.
Do not include information where the supporting evidence for it is not provided.

---Target response length and format---

"Multiple Paragraphs"

---Data tables---

{context_data}

Add sections and commentary to the response as appropriate for the length and format. Style the response in markdown.
Your output language needs to be consistent with the language of the query.

{query}
"""


PROMPT_HYBRID = """You are a professional text integration assistant tasked with merging two different responses (one focusing on local details and the other on global understanding) into a higher-quality hybrid response.

The input includes a question and two types of responses (local and global).

Question: {question}

Local Response: {local_ans}

Global Response: {global_ans}

The integration principles you need to follow are:

Prioritize retaining the core framework of the global response.
Selectively supplement key details from the local response.
Remove redundant information.
Maintain logical coherence.
Ensure the final response does not exceed 50% of the total length of the original responses.
Your integrated response:
"""

import asyncio


async def HybridQA(query, answer1, answer2, LLM_type, model_name):
    prompt = PROMPT_HYBRID.format(question=query, local_ans=answer1, global_ans=answer2)
    ans = call_LLM(prompt=prompt, LLM_type=LLM_type, model_name=model_name)
    return ans


def HybridQA1(query, answer1, answer2, LLM_type, model_name):
    prompt = PROMPT_HYBRID.format(question=query, local_ans=answer1, global_ans=answer2)
    ans = call_LLM(prompt=prompt, LLM_type=LLM_type, model_name=model_name)
    return ans


async def QA(filename, query, query_mode, LLM_type, model_name, k):

    overall_chunks = []

    if query_mode == "naive":

        v = get_embedding(text=query, Embedding_type="Silicon", model_name="Pro/BAAI/bge-m3")
        related_chunks = search_chunks(filename, v, 60)
        related_chunks = truncate_list_by_token_size(related_chunks, 4000)

        # 添加进overall
        for each in related_chunks:
            overall_chunks.append(each)


        section = "--New Chunks--\n".join([c["text"] for c in related_chunks])
        prompt = PROMPT_NAIVE.format(content_data=section, query=query)
        logger.info(f"准备访问LLM")
        ans = call_LLM(prompt=prompt, LLM_type=LLM_type, model_name=model_name)
        print(ans)

        write_jsonl_file("相关文本块-局部.jsonl",overall_chunks)

        return ans

    elif query_mode == "keyword":
        ans = call_LLM(prompt=PROMPT_KEYWORD.format(query=query), LLM_type=LLM_type, model_name=model_name)
        ans = extract_json(ans)

        logger.info(f"keywords提取结果：{ans}")
        keywords = json.loads(ans)

        context_pool = []

        # 处理highlevel
        if len(keywords["high_level_keywords"]) > 0:
            highlevelwords = " ".join(word for word in keywords["high_level_keywords"])
            v_h = get_embedding(text=highlevelwords, Embedding_type="Silicon", model_name="Pro/BAAI/bge-m3")
            # highlevelwords匹配
            highlevelwords_global = search_global(filename, v_h, k)
            logger.info("highlevelwords匹配的前k个global：" + str(highlevelwords_global))
            for each in highlevelwords_global:
                text = "\"" + each["global_name"] + "\": " + each["description"] + "\n\n"
                context_pool.append(text)

            highlevelwords_group = search_group(filename, v_h, k)
            logger.info("highlevelwords匹配的前k个group：" + str(highlevelwords_group))
            for each in highlevelwords_group:
                text = "\"" + each["group_name"] + "\": " + each["description"] + "\n\n"
                context_pool.append(text)

            highlevelwords_relation = search_relation(filename, v_h, k)
            logger.info("highlevelwords匹配的前k个relation：" + str(highlevelwords_relation))
            for each in highlevelwords_relation:
                text = "relationship: " + each["description"]
                context_pool.append(text)


        # 处理lowlevel
        if len(keywords["low_level_keywords"]) > 0:
            lowlevelwords = " ".join(word for word in keywords["low_level_keywords"])

            v_l = get_embedding(text=lowlevelwords, Embedding_type="Silicon", model_name="Pro/BAAI/bge-m3")
            # lowlevelwords匹配
            lowlevelwords_global = search_global(filename, v_l, k)
            logger.info("lowlevelwords匹配的前k个global：" + str(lowlevelwords_global))
            for each in lowlevelwords_global:
                text = "\"" + each["global_name"] + "\": " + each["description"] + "\n\n"
                context_pool.append(text)

            lowlevelwords_group = search_group(filename, v_l, k)
            logger.info("lowlevelwords匹配的前k个group：" + str(lowlevelwords_group))
            for each in lowlevelwords_group:
                text = "\"" + each["group_name"] + "\": " + each["description"] + "\n\n"
                context_pool.append(text)

            lowlevelwords_relation = search_relation(filename, v_l, k)
            logger.info("lowlevelwords匹配的前k个relation：" + str(lowlevelwords_relation))
            for each in lowlevelwords_relation:
                text = "\"relationship\": " + each["description"] + "\n\n"
                context_pool.append(text)

        v = get_embedding(text=query, Embedding_type="Silicon", model_name="Pro/BAAI/bge-m3")



        # query直接匹配
        query_global = search_global(filename, v, k)
        logger.info("问题直接匹配的前k个global：" + str(query_global))
        for each in query_global:
            text = "\""+each["global_name"]+"\": " + each["description"] + "\n\n"
            context_pool.append(text)
        query_group = search_group(filename, v, k)
        logger.info("问题直接匹配的前k个group：" + str(query_group))
        for each in query_group:
            text = "\""+each["group_name"]+"\": " + each["description"] + "\n\n"
            context_pool.append(text)
        query_relation = search_relation(filename, v, k)
        logger.info("问题直接匹配的前k个relation：" + str(query_relation))
        for each in query_relation:
            text = "\"relationship\": " + each["description"] + "\n\n"
            context_pool.append(text)

        print("context_pool去重前："+str(len(context_pool)))
        context_pool = list(set(context_pool))
        print("context_pool去重后："+str(len(context_pool)))

        reranked = rerank(query, context_pool, top_n=k)

        final_context = []
        for each in reranked['results']:
            final_context.append(context_pool[each['index']])

        print("原始长度：" + str(count_list_tokens(final_context)))
        final_context = truncate_list_by_token_size2(final_context, 4000)
        print("截断后长度：" + str(count_list_tokens(final_context)))

        # final_context 写入 overall
        for each in final_context:
            overall_chunks.append(each)
        write_jsonl_file("相关文本块-全局.jsonl", overall_chunks)

        ans = call_LLM(prompt=PROMPT_GLOBAL.format(context_data="\n".join(final_context), query=query), LLM_type=LLM_type, model_name=model_name)
        print(ans)
        return ans
    else:
        return None


def QA_s(filename, query, query_mode, LLM_type, model_name, k):

    overall_chunks = []

    if query_mode == "naive":

        v = get_embedding(text=query, Embedding_type="Silicon", model_name="Pro/BAAI/bge-m3")
        related_chunks = search_chunks(filename, v, 60)
        related_chunks = truncate_list_by_token_size(related_chunks, 4000)

        # 添加进overall
        for each in related_chunks:
            overall_chunks.append(each)


        section = "--New Chunks--\n".join([c["text"] for c in related_chunks])
        prompt = PROMPT_NAIVE.format(content_data=section, query=query)
        logger.info(f"准备访问LLM")
        ans = call_LLM(prompt=prompt, LLM_type=LLM_type, model_name=model_name)
        print(ans)

        write_jsonl_file("相关文本块-局部.jsonl",overall_chunks)

        return ans

    elif query_mode == "keyword":
        ans = call_LLM(prompt=PROMPT_KEYWORD.format(query=query), LLM_type=LLM_type, model_name=model_name)
        ans = extract_json(ans)

        logger.info(f"keywords提取结果：{ans}")
        keywords = json.loads(ans)

        context_pool = []

        # 处理highlevel
        if len(keywords["high_level_keywords"]) > 0:
            highlevelwords = " ".join(word for word in keywords["high_level_keywords"])
            v_h = get_embedding(text=highlevelwords, Embedding_type="Silicon", model_name="Pro/BAAI/bge-m3")
            # highlevelwords匹配
            highlevelwords_global = search_global(filename, v_h, k)
            logger.info("highlevelwords匹配的前k个global：" + str(highlevelwords_global))
            for each in highlevelwords_global:
                text = "\"" + each["global_name"] + "\": " + each["description"] + "\n\n"
                context_pool.append(text)

            highlevelwords_group = search_group(filename, v_h, k)
            logger.info("highlevelwords匹配的前k个group：" + str(highlevelwords_group))
            for each in highlevelwords_group:
                text = "\"" + each["group_name"] + "\": " + each["description"] + "\n\n"
                context_pool.append(text)

            highlevelwords_relation = search_relation(filename, v_h, k)
            logger.info("highlevelwords匹配的前k个relation：" + str(highlevelwords_relation))
            for each in highlevelwords_relation:
                text = "relationship: " + each["description"]
                context_pool.append(text)


        # 处理lowlevel
        if len(keywords["low_level_keywords"]) > 0:
            lowlevelwords = " ".join(word for word in keywords["low_level_keywords"])

            v_l = get_embedding(text=lowlevelwords, Embedding_type="Silicon", model_name="Pro/BAAI/bge-m3")
            # lowlevelwords匹配
            lowlevelwords_global = search_global(filename, v_l, k)
            logger.info("lowlevelwords匹配的前k个global：" + str(lowlevelwords_global))
            for each in lowlevelwords_global:
                text = "\"" + each["global_name"] + "\": " + each["description"] + "\n\n"
                context_pool.append(text)

            lowlevelwords_group = search_group(filename, v_l, k)
            logger.info("lowlevelwords匹配的前k个group：" + str(lowlevelwords_group))
            for each in lowlevelwords_group:
                text = "\"" + each["group_name"] + "\": " + each["description"] + "\n\n"
                context_pool.append(text)

            lowlevelwords_relation = search_relation(filename, v_l, k)
            logger.info("lowlevelwords匹配的前k个relation：" + str(lowlevelwords_relation))
            for each in lowlevelwords_relation:
                text = "\"relationship\": " + each["description"] + "\n\n"
                context_pool.append(text)

        v = get_embedding(text=query, Embedding_type="Silicon", model_name="Pro/BAAI/bge-m3")



        # query直接匹配
        query_global = search_global(filename, v, k)
        logger.info("问题直接匹配的前k个global：" + str(query_global))
        for each in query_global:
            text = "\""+each["global_name"]+"\": " + each["description"] + "\n\n"
            context_pool.append(text)
        query_group = search_group(filename, v, k)
        logger.info("问题直接匹配的前k个group：" + str(query_group))
        for each in query_group:
            text = "\""+each["group_name"]+"\": " + each["description"] + "\n\n"
            context_pool.append(text)
        query_relation = search_relation(filename, v, k)
        logger.info("问题直接匹配的前k个relation：" + str(query_relation))
        for each in query_relation:
            text = "\"relationship\": " + each["description"] + "\n\n"
            context_pool.append(text)

        print("context_pool去重前："+str(len(context_pool)))
        context_pool = list(set(context_pool))
        print("context_pool去重后："+str(len(context_pool)))

        reranked = rerank(query, context_pool, top_n=k)

        final_context = []
        for each in reranked['results']:
            final_context.append(context_pool[each['index']])

        print("原始长度：" + str(count_list_tokens(final_context)))
        final_context = truncate_list_by_token_size2(final_context, 4000)
        print("截断后长度：" + str(count_list_tokens(final_context)))

        # final_context 写入 overall
        for each in final_context:
            overall_chunks.append(each)
        write_jsonl_file("相关文本块-全局.jsonl", overall_chunks)

        ans = call_LLM(prompt=PROMPT_GLOBAL.format(context_data="\n".join(final_context), query=query), LLM_type=LLM_type, model_name=model_name)
        print(ans)
        return ans
    else:
        return None


async def main(questions, filename, LLM_type, model_name_1, model_name_2, k):

    # for question in questions:
    #     naive_ans_1, global_ans_1, naive_ans_2, global_ans_2 = await asyncio.gather(
    #         QA(filename, question, "naive", LLM_type, model_name_1, k),
    #         QA(filename, question, "keyword", LLM_type, model_name_1, k),
    #         QA(filename, question, "naive", LLM_type, model_name_2, k),
    #         QA(filename, question, "keyword", LLM_type, model_name_2, math.floor(k/2))
    #     )



    for question in questions:
        naive_ans_1, global_ans_1 = await asyncio.gather(
            QA(filename, question, "naive", LLM_type, model_name_1, k),
            QA(filename, question, "keyword", LLM_type, model_name_1, k)
        )

        hybrid_ans = await asyncio.gather(
            HybridQA(question, naive_ans_1, global_ans_1, LLM_type, model_name_1)
        )

        print("混合回答：")
        print(hybrid_ans)

        high_level_models = {"Tom": naive_ans_1, "Jack": global_ans_1, "小哈": hybrid_ans}
        # low_level_models = {"小伟": naive_ans_2, "小唐": global_ans_2}

        # 做记录
        entry = {"query": question}
        entry.update(high_level_models)
        # entry.update(low_level_models)
        append_dict_to_jsonl("TEST/QA_test.jsonl", entry)


def QA1(question, filename, LLM_type, model_name_1, k):
    # 创建线程池
    with ThreadPoolExecutor(max_workers=2) as executor:
        # 提交两个并行任务
        future_naive = executor.submit(QA_s, filename, question, "naive", LLM_type, model_name_1, k)
        future_global = executor.submit(QA_s, filename, question, "keyword", LLM_type, model_name_1, k)

        # 获取结果（会阻塞直到任务完成）
        naive_ans_1 = future_naive.result()
        global_ans_1 = future_global.result()

    # 执行混合问答
    hybrid_ans = HybridQA1(question, naive_ans_1, global_ans_1, LLM_type, model_name_1)
    print("混合回答：")
    return hybrid_ans


if __name__ == '__main__':
    filename = "fiction_1"
    LLM_type = "Silicon"
    model_name_1 = "Pro/deepseek-ai/DeepSeek-V3"
    model_name_2 = "Pro/Qwen/Qwen2.5-7B-Instruct" # 你也可以换成其他的试试 比如14B 32B 72B 72B几乎是一般个人部署的上限了


    # 读取txt文件中的每一行为字符串列表
    with open("QA_List.txt", "r", encoding="utf-8") as file:
        questions = [line.strip() for line in file]

    print(questions)

    # asyncio.run(main(questions, filename, LLM_type, model_name_1, model_name_2, 40))
    print(QA1(questions[0], filename, LLM_type, model_name_1, 40))






