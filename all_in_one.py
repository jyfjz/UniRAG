from DeleteALL import delete_all
from component.step0_0 import main0_0
from component.step0_1_0 import main0_1_0
from component.step0_1_1 import main0_1_1
from component.step0_2 import main0_2
from component.step2_0 import main2_0
from component.step2_1 import main2_1
from component.step2_2 import entities_fusion
from component.step3_0 import main3_0
from component.step3_1 import main3_1
from component.step3_2 import merge_fusion
from component.step3_3 import main3_3
from component.step3_4 import merge_fusion_global
from component.step4_1 import main4_1
from component.step4_2 import construct_faiss_index
from config.logger_config import setup_logger
import time

# 需要处理文档的名称
FILENAME = "literature_2"
WORKERS = 100
LLM_type = "Silicon"  # TX  Silicon
model_name = "Pro/deepseek-ai/DeepSeek-V3"  # deepseek-r1 Pro/deepseek-ai/DeepSeek-V3
json_mode = True
# 日志文件路径
log_file_path = 'UniRAG.log'
# 设置日志记录器
logger = setup_logger(log_file_path)


if __name__ == '__main__':
    start_time = time.time()
    filename = FILENAME
    print("------------------------开始处理-----------------------------")
    main0_0(filename, logger)
    print("------------------------开始处理main0_0-----------------------------")
    main0_1_0(filename, LLM_type, model_name, json_mode, WORKERS, logger)
    print("------------------------开始处理main0_1_1-----------------------------")
    main0_1_1(filename, LLM_type, model_name, json_mode, WORKERS, logger)
    print("------------------------开始处理main0_2-----------------------------")
    main0_2(filename, logger)
    print("------------------------开始处理main2_0-----------------------------")
    main2_0(filename, LLM_type, model_name, json_mode, WORKERS, logger)
    print("------------------------开始处理main2_1-----------------------------")
    main2_1(filename, LLM_type, model_name, json_mode, WORKERS, logger)
    print("------------------------开始处理entities_fusion-----------------------------")
    entities_fusion(filename, logger)
    print("------------------------开始处理delete_all-----------------------------")
    delete_all()
    print("------------------------开始处理main3_0-----------------------------")
    main3_0(filename, logger)
    print("------------------------开始处理main3_1-----------------------------")
    main3_1(filename, LLM_type, model_name, WORKERS, logger)
    print("------------------------开始处理merge_fusion-----------------------------")
    merge_fusion(filename)
    print("------------------------开始处理main3_3-----------------------------")
    main3_3(filename, LLM_type, model_name, WORKERS, logger)
    print("------------------------开始处理merge_fusion_global-----------------------------")
    merge_fusion_global(filename)
    print("------------------------开始处理main4_1-----------------------------")
    main4_1(filename, WORKERS, logger)
    print("------------------------开始处理construct_faiss_index-----------------------------")
    construct_faiss_index(filename)
    print("------------------------全部处理完成-----------------------------")

    # 记录结束时间
    end_time = time.time()

    # 计算经过的时间
    elapsed_time = end_time - start_time

    # 将秒转换为小时、分钟和秒
    hours, rem = divmod(elapsed_time, 3600)
    minutes, seconds = divmod(rem, 60)

    # 打印结果
    print("耗时: {:0>2}:{:0>2}:{:05.2f}".format(int(hours), int(minutes), seconds))






