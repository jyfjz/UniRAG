import os
import sys
import yaml
from pathlib import Path

from utils.path_manager import PathManager
from workflows.pipeline_step0_split import main0_0
from config.logger_config import setup_logger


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


def run():
    """
    程序的主入口点。
    """
    config = load_config()
    filename_to_process = "ydt"  # 小说名，不带.txt后缀
    paths = PathManager(config, filename_to_process)
    # 设置日志记录器
    # 日志文件的路径现在完全由配置文件驱动
    logger = setup_logger(paths.log_dir)

    logger.info("================ 程序启动 (Step 0_0: 文本分割) ================")

    # 执行主流程
    try:
        # 调用重构后的 main0_0，并传入配置对象
        main0_0(paths, config, logger)
    except Exception as e:
        logger.error("程序执行过程中发生未捕获的异常:", exc_info=True)

    logger.info("================ 程序结束 (Step 0_0: 文本分割) ================")


if __name__ == '__main__':
    run()
