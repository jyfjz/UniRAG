from pathlib import Path
import shutil
import os


class PathManager:
    """
    一个专门用于管理项目文件和目录路径的外部类。
    所有路径生成逻辑都集中在这里，方便统一修改和维护。
    """
    # 1. 动态计算项目根目录
    #    __file__ 是 path_manager.py 的路径
    #    Path(__file__).resolve().parent 是 utils 目录
    #    .parent 会再往上一级，得到 uni-rag/ 根目录
    PROJECT_ROOT = Path(__file__).resolve().parent.parent

    def __init__(self, config: dict, textname: str):
        """
        初始化路径管理器。
        :param config: 从 config.yaml 加载的配置字典。
        :param textname: 目标文本的名称，用于构建特定的子目录和文件名。
        """
        if not textname:
            raise ValueError("textname 不能为空")

        # 从配置中获取相对路径名
        root_data_dir_name = config['paths']['root_data_dir']
        temp_dir_base_name = config['paths']['temp_dir']
        log_dir_base_name = config['paths']['log_dir']
        log_dir_filename = config['paths']['log_filename']

        # 将项目根目录与相对路径名拼接，形成绝对路径
        self.data_dir = self.PROJECT_ROOT / root_data_dir_name
        self.temp_root_dir = self.PROJECT_ROOT / temp_dir_base_name
        self.log_directory = self.PROJECT_ROOT / log_dir_base_name
        self.log_dir = self.log_directory / log_dir_filename
        self.textname = textname

        # --- 后续所有路径都基于上面已修正的绝对路径构建 ---

        # --- 源文件 ---
        self.source_file = self.data_dir / f"{self.textname}.txt"

        # --- 输出目录 ---
        self.chunks_dir = self.data_dir / "Chunks"
        self.large_chunks_dir = self.chunks_dir / f"{self.textname}_Large"
        # text分析结果目录
        self.data_filename_dir = self.data_dir / f"{self.textname}"

        # 小块文件的目录名现在也由配置驱动
        small_chunk_size = config['processing']['splitting']['small_chunk_size']
        self.small_chunks_dir = self.chunks_dir / f"{self.textname}_Small_{small_chunk_size}"

        # text分析结果文件
        self.text_analysis_file = self.data_filename_dir / f"{self.textname}_text_analysis.jsonl"
        # 抽取分析结果文件
        self.extract_result_file = self.data_filename_dir / f"{self.textname}_extract_result.jsonl"

        # --- 临时目录 ---
        self.task_temp_dir = self.temp_root_dir / self.textname
        self.temp_large_dir = self.task_temp_dir / "temp_large"

        # --- 初始化时即确保核心目录存在 ---
        self.chunks_dir.mkdir(parents=True, exist_ok=True)
        self.task_temp_dir.mkdir(parents=True, exist_ok=True)
        self.data_filename_dir.mkdir(parents=True, exist_ok=True)
        self.log_directory.mkdir(parents=True, exist_ok=True)

    def get_temp_small_dir(self, large_chunk_index: str) -> Path:
        """根据大块索引生成对应的临时小块目录"""
        path = self.task_temp_dir / f"temp_small_{large_chunk_index}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def clean_temp_dirs(self):
        """清理当前任务的所有临时文件"""
        if self.task_temp_dir.exists():
            shutil.rmtree(self.task_temp_dir)

    def clean_output_dirs(self):
        """清理当前任务的所有输出文件"""
        if self.large_chunks_dir.exists():
            shutil.rmtree(self.large_chunks_dir)
        if self.small_chunks_dir.exists():
            shutil.rmtree(self.small_chunks_dir)

    def get_large_chunk_path(self, large_chunk_index: int) -> Path:
        if self.large_chunks_dir.exists():
            return Path(os.path.join(self.large_chunks_dir, f"chunk_{large_chunk_index:04d}.txt"))
        else:
            return None

    def get_small_chunk_path(self, large_chunk_index: int, small_chunk_index: int):
        if self.small_chunks_dir.exists():
            return Path(os.path.join(self.small_chunks_dir,
                                     f"{self.textname}_{large_chunk_index:04d}_{small_chunk_index:04d}.txt"))



