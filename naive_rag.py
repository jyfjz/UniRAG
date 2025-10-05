import os
import faiss
import numpy as np

from Neo4j_tools import fetch_all_nodes, add_embedding_attr_global
from llm_core import call_LLM, get_embedding
from config.logger_config import setup_logger
from tools import read_jsonl_to_list, count_txt_files, reset_jsonl_file, append_dict_to_jsonl, count_lines, \
    truncate_list_by_token_size, search_chunks2

from concurrent.futures import ThreadPoolExecutor, as_completed
# 日志文件路径
log_file_path = 'NaiveRAG.log'
# 设置日志记录器
logger = setup_logger(log_file_path)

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

def chunk_embedding(filename, Embedding_type, model_name, chunk, processed_list):
    chunk_id = chunk["n"]["id"]
    index = chunk["n"]["index"]

    for each in processed_list:
        if each["id"] == chunk_id:
            logger.info(f"{chunk_id} 已经处理过, 跳过")
            return

    logger.info(f"正在处理原文段 {chunk_id}")
    chunk_text = chunk["n"]["text"]
    chunk_embedding = get_embedding(text=chunk_text, Embedding_type=Embedding_type, model_name=model_name)
    add_embedding_attr_global(label="Chunk", key="id", value=chunk_id, desc=chunk_embedding)
    entry = {"index": index, "id": chunk_id, "text": chunk_text, "embedding": chunk_embedding}
    append_dict_to_jsonl(f"Data/{filename}/{filename}_chunk_embedding_naive.jsonl", entry)


def chunks_embedding(filename, Embedding_type, model_name, workers):
    chunks_list = fetch_all_nodes("Chunk")
    processed_list = read_jsonl_to_list(f"Data/{filename}/{filename}_chunk_embedding_naive.jsonl")

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = []
        for chunk in chunks_list:
            future = executor.submit(chunk_embedding, filename, Embedding_type, model_name, chunk, processed_list)
            futures.append(future)

        for future in as_completed(futures):
            try:
                future.result()  # 获取任务的返回结果
            except Exception as e:
                print(f"任务执行出错: {e}")


def go_embedding(filename, workers):

    # 首先判断Data/{filename}/{filename}_chunk_embedding_naive.jsonl是否存在
    if os.path.exists(f"Data/{filename}/{filename}_chunk_embedding_naive.jsonl"):
        logger.info(f"文件{filename}的基础向量库存在，不需要重新向量化嵌入。")
    else:
        logger.info(f"文件{filename}的基础向量库不存在。开始向量化嵌入")
        reset_jsonl_file(f"Data/{filename}/{filename}_chunk_embedding_naive.jsonl")
        chunks_embedding(filename, "Silicon", "Pro/BAAI/bge-m3", workers)
        processed_counts = count_lines(f"Data/{filename}/{filename}_chunk_embedding_naive.jsonl")

        logger.info(f"已处理原文段数：{processed_counts}")
        total_counts = count_txt_files(f"Data/Chunks/{filename}_Small")

        while processed_counts < total_counts:
            chunks_embedding(filename, "Silicon", "Pro/BAAI/bge-m3", workers)
            processed_counts = count_lines(f"Data/{filename}/{filename}_chunk_embedding_naive.jsonl")


def construct_faiss_index(filename):

    # 检查Vector/{filename}_chunk_index.faiss 是否存在
    if os.path.exists(f"Vector/{filename}_chunk_index_naive.faiss"):
        logger.info(f"文件{filename}的基础向量库存在，不需要jsonl转faiss。")
    else:
        logger.info(f"文件{filename}的基础向量库不存在。开始jsonl转faiss")
        vectors_data = read_jsonl_to_list(f"Data/{filename}/{filename}_chunk_embedding_naive.jsonl")
        description_vectors = np.array([item["embedding"] for item in vectors_data], dtype=np.float32)
        d = description_vectors.shape[1]
        chunk_index = faiss.IndexFlatL2(d)
        chunk_index.add(description_vectors)
        faiss.write_index(chunk_index, f"Vector/{filename}_chunk_index_naive.faiss")




def QA(filename, query, LLM_type, model_name, k):
    v = get_embedding(text=query, Embedding_type="Silicon", model_name="Pro/BAAI/bge-m3")
    related_chunks = search_chunks2(filename, v, k)
    related_chunks = truncate_list_by_token_size(related_chunks, 4000)
    section = "--New Chunks--\n".join([c["text"] for c in related_chunks])
    prompt = PROMPT_NAIVE.format(content_data=section, query=query)
    logger.info(f"准备访问LLM")
    ans = call_LLM(prompt=prompt, LLM_type=LLM_type, model_name=model_name)
    print(ans)
    return ans

def naive_QA(filename, query):
    workers = 10
    go_embedding(filename, workers)
    construct_faiss_index(filename)
    return QA(filename, query, "DeepSeek", "deepseek-chat", 60)



if __name__ == '__main__':

    filename = "cooking_13"
    workers = 10
    query = "Who is the target audience for this book?"
    naive_QA(filename, query)


