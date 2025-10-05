import datetime
import json
import threading
import time
import requests

from openai import OpenAI
from tools import extract_json, append_dict_to_jsonl
# from logger_config import setup_logger
# # 日志文件路径
# log_file_path = 'MyRAG.log'
# # 设置日志记录器
# logger = setup_logger(log_file_path)
save_slot = "llm_call10"
save_slot_embedding = "embedding_call002"

# SILICONCLOUD_API_KEYS = ["sk-urmkueripvadmnsfoeswacjufqukqdogopjpctxxhqijxofb", "sk-vzagbwfrmogslyxfbznxepubqmpihefggzxovxjivirjyxbw", "sk-kyyxisvhwzjkichrbcknswrrlkjnvcjjdxhlvsrvtkqedrye", "sk-fmjhbfuiyztvmobkadvamlodqmeowwfwngjpctyalfinpaye", "sk-zvictsygqjbwegfgfvxkxahfodohuuwlgppkjwgrlkvxjkzk"]

SILICONCLOUD_API_KEYS = ["sk-drhxmdqqhnalqtigqztamjbbajlfbeyickpiinpbuylvrihj"]

DEEPSEEK_API_KEY = "sk-8635b3d207b846918a759b4bbd7d1151"
QWEN_API_KEY = "sk-sQtm2e7Ce4"
GLM_API = "8932540170944a129b087d20d5ef7bb0.R8XBsih8OKlLA4HV"
HW_API = "vkwGxIl2OzP_YSMMNKdq_dAxGty8_JY2YyzaCv2N9IT-TXRlFJY2pVHsDnPK7rO_cCIY1LxojPgNnR5xjpu0nA"
TX_API = "sk-3pvHSvxJv9mEFRZcqM4D4wc8cqpRgPWeQprO3K8VkzOfTuhi"

DMX_API = "sk-aEZklNvHY9GPGGTVKiJdj3YNTR34sDBqvRVmK919VlXnSFc6"
ARK_API = "5c7ce831-f92a-4597-b5dd-e6fa3b7390dd"

class RoundRobin:
    def __init__(self, items):
        self.items = items
        self.index = 0
        self.lock = threading.Lock()

    def next(self):
        with self.lock:
            item = self.items[self.index]
            self.index = (self.index + 1) % len(self.items)
            return item

# 初始化轮询器
silicon_round_robin = RoundRobin(SILICONCLOUD_API_KEYS)

def get_client(llm_name: str):
    if llm_name == "Silicon":
        client = OpenAI(api_key=silicon_round_robin.next(), base_url="https://api.siliconflow.cn/v1")
    elif llm_name == "DeepSeek":
        client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com/v1")
    elif llm_name == "Qwen":
        client = OpenAI(api_key=QWEN_API_KEY, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")
    elif llm_name == "GLM":
        client = OpenAI(api_key=GLM_API, base_url="https://open.bigmodel.cn/api/paas/v4")
    elif llm_name == "X":
        client = OpenAI(api_key="AAA", base_url="http://10.196.83.122:10007/v1")
    elif llm_name == "HW":
        client = OpenAI(api_key=HW_API, base_url="https://infer-modelarts-cn-southwest-2.myhuaweicloud.com/v1/infers/f354eacc-a2c5-43b4-a785-e5aadca988b3/v1")
    elif llm_name == "TX":
        client = OpenAI(api_key=TX_API, base_url="https://api.lkeap.cloud.tencent.com/v1")
    elif llm_name == "DMX":
        client = OpenAI(api_key=DMX_API, base_url="https://www.dmxapi.cn/v1")
    elif llm_name == "ARK":
        client = OpenAI(api_key=ARK_API, base_url="https://ark.cn-beijing.volces.com/api/v3")
    else:
        raise ValueError("Invalid LLM name")
    return client


def call_LLM(**kwargs):
    # 记录开始时间
    start_time = time.time()
    required_keys = ["prompt", "LLM_type"]
    for key in required_keys:
        if key not in kwargs:
            raise ValueError(f"Missing required argument: {key}")
    LLM_type = kwargs.get("LLM_type")
    if LLM_type == "Silicon":
        model_name = kwargs.get("model_name", "Pro/deepseek-ai/DeepSeek-V3")
        client = get_client(LLM_type)
    elif LLM_type == "DeepSeek":
        model_name = kwargs.get("model_name", "deepseek-chat")
        client = get_client(LLM_type)
    elif LLM_type == "Qwen":
        model_name = kwargs.get("model_name", "qwen-max-0125")
        client = get_client(LLM_type)
    elif LLM_type == "GLM":
        model_name = kwargs.get("model_name", "glm-4-air")
        client = get_client(LLM_type)
    elif LLM_type == "X":
        model_name = kwargs.get("model_name", "R1-Qwen-7B")
        client = get_client(LLM_type)
    elif LLM_type == "HW":
        model_name = kwargs.get("model_name", "DeepSeek-V3")
        client = get_client(LLM_type)
    elif LLM_type == "TX":
        model_name = kwargs.get("model_name", "deepseek-r1")
        client = get_client(LLM_type)
    elif LLM_type == "DMX":
        model_name = kwargs.get("model_name", "claude-3-7-sonnet-20250219")
        client = get_client(LLM_type)
    elif LLM_type == "ARK":
        model_name = kwargs.get("model_name", "deepseek-r1-250120")
        client = get_client(LLM_type)
    else:
        raise ValueError("Invalid LLM name" + LLM_type)

    # 检查入参中是否需要json输出
    if kwargs.get("json_output", False):
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {'role': 'user',
                 'content': kwargs.get("prompt")}
            ],
            stream=False,
            response_format={
                'type': 'json_object'
            }
        )
    else:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {'role': 'user',
                 'content': kwargs.get("prompt")}
            ],
            stream=False
        )
    # 记录结束时间
    end_time = time.time()

    # 计算耗时 保留两位小数
    elapsed_time = round(end_time - start_time, 2)
    prompt = kwargs.get("prompt")
    # 写入本地jsonl文件记录调用
    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = {
        "timestamp": current_time,
        "cost_time": elapsed_time,
        "token": getattr(response.usage, 'total_tokens', 0),
        "LLM_type": LLM_type,
        "model_name": model_name,
        "speed": round(response.usage.completion_tokens / elapsed_time, 2) if hasattr(response.usage, 'completion_tokens') else 0,
        "prompt": kwargs.get("prompt"),
        "response": response.choices[0].message.content
    }
    with open(f"{save_slot}.jsonl", "a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    result_text = response.choices[0].message.content


    # 检查入参中是否需要json输出
    if kwargs.get("json_output", False):
        try:
            result_json = json.loads(result_text)
            # 写入logger
            # logger.info(f"{current_time} {LLM_type} {model_name} {prompt} {result_json}")
            return result_json
        except json.JSONDecodeError:
            try_result = extract_json(result_text)
            try:
                result_json = json.loads(try_result)
                # 写入logger
                # logger.info(f"经过修复，JSON 解析成功 {current_time} {LLM_type} {model_name} {prompt} {result_json}")
                return result_json
            except json.JSONDecodeError:
                # logger.error(f"JSON 最终还是解析失败:{current_time} {LLM_type} {model_name} {prompt} {result_text}")
                return "JSON decode error " + str(current_time)
    else:
        return result_text

def get_embedding(**kwargs):
    start_time = time.time()
    required_keys = ["text", "Embedding_type"]
    for key in required_keys:
        if key not in kwargs:
            raise ValueError(f"Missing required argument: {key}")
    Embedding_type = kwargs.get("Embedding_type")
    if Embedding_type == "Silicon":
        model_name = kwargs.get("model_name", "Pro/BAAI/bge-m3")
        client = get_client(Embedding_type)
    else:
        raise ValueError("Invalid Embedding name")
    response = client.embeddings.create(
        model=model_name,
        input=kwargs.get("text")
    )
    end_time = time.time()
    elapsed_time = round(end_time - start_time, 2)
    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = {
        "timestamp": current_time,
        "cost_time": elapsed_time,
        "token": getattr(response.usage, 'total_tokens', 0),
        "Embedding_type": Embedding_type,
        "model_name": model_name,
        "speed": round(response.usage.total_tokens / elapsed_time, 2) if hasattr(response.usage, 'completion_tokens') else 0,
        "text": kwargs.get("text"),
        "response": response.data[0].embedding
    }
    append_dict_to_jsonl(f"{save_slot_embedding}.jsonl", log_entry)

    return response.data[0].embedding

def rerank(query, documents, model="BAAI/bge-reranker-v2-m3", top_n=10, return_documents=False, max_chunks_per_doc=1024,
           overlap_tokens=80, token=silicon_round_robin.next()):
    """
    调用 SiliconFlow 的 Reranker 模型进行文档重排序。

    :param query: 查询字符串
    :param documents: 文档列表，例如 ["苹果", "香蕉", "水果", "蔬菜"]
    :param model: 使用的模型名称，默认为 "BAAI/bge-reranker-v2-m3"
    :param top_n: 返回的文档数量，默认为 10
    :param return_documents: 是否返回文档内容，默认为 False
    :param max_chunks_per_doc: 每个文档的最大分块数，默认为 1024
    :param overlap_tokens: 分块之间的重叠 token 数，默认为 80
    :param token: API 的认证 token
    :return: API 的响应结果
    """
    url = "https://api.siliconflow.cn/v1/rerank"

    payload = {
        "model": model,
        "query": query,
        "documents": documents,
        "top_n": top_n,
        "return_documents": return_documents,
        "max_chunks_per_doc": max_chunks_per_doc,
        "overlap_tokens": overlap_tokens
    }

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }

    response = requests.post(url, json=payload, headers=headers)

    if response.status_code == 200:
        return response.json()
    else:
        response.raise_for_status()


def read_text_from_file(path):
    """从指定路径的文件读取文本内容"""
    try:
        with open(path, "r", encoding="utf-8") as file:
            return file.read()
    except FileNotFoundError:
        print(f"错误：文件 '{path}' 未找到。")
        return None
    except Exception as e:
        print(f"发生错误：{e}")
        return None


if __name__ == '__main__':
    # 测试代码
    prompt = "帮我想一个朋克修仙世界观"
    result = call_LLM(prompt=prompt, LLM_type="ARK", model_name="doubao-1-5-pro-32k-250115") # model_name="Pro/deepseek-ai/DeepSeek-V3"
    # result = get_embedding(text=prompt, Embedding_type="TX")
    print(result)

