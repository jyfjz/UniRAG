from config.logger_config import setup_logger

# 日志文件路径
log_file_path = 'UniRAG.log'
# 设置日志记录器
logger = setup_logger(log_file_path)


if __name__ == '__main__':
    print("开始执行step-X")