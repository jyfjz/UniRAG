import os
import re
import shutil
from glob import glob

# 从其他模块导入必要的函数和变量
from processing.text_splitter import split_novel_smart
from utils.path_manager import PathManager


def split_twice(paths: PathManager, config: dict, logger):
    """
    执行二次分割，所有路径均由 PathManager 提供。
    """
    logger.info(f"开始对 '{paths.textname}' 执行二次分割流程...")

    # 从配置中获取分割尺寸
    target_size = config['processing']['splitting']['small_chunk_size']
    large_target_size = config['processing']['splitting']['large_chunk_size']

    # 清理旧的临时文件和输出，确保每次运行都是干净的
    paths.clean_temp_dirs()
    paths.small_chunks_dir.mkdir(exist_ok=True)

    # --- 第一次拆分 ---
    logger.info(f"阶段1: 分割为大块 -> {paths.temp_large_dir}")
    split_novel_smart(str(paths.source_file), str(paths.temp_large_dir), target_size=large_target_size)
    logger.info("--- 阶段1: 大文件块分割完成 ---")

    # --- 第二次拆分 ---
    logger.info(f"阶段2: 分割为小块 -> {paths.small_chunks_dir}")
    large_chunks = sorted(glob(os.path.join(paths.temp_large_dir, "chunk_*.txt")))

    for large_chunk_path in large_chunks:
        match = re.search(r"chunk_(\d+).txt", os.path.basename(large_chunk_path))
        if not match:
            continue

        large_num = int(match.group(1))
        temp_small_dir = paths.get_temp_small_dir(str(large_num))

        split_novel_smart(large_chunk_path, str(temp_small_dir), target_size=target_size)

        small_chunks = sorted(glob(os.path.join(temp_small_dir, "chunk_*.txt")))
        for small_chunk_index, small_chunk_path in enumerate(small_chunks, 1):
            # 构建包含大块和小块索引的新文件名
            new_name = f"{paths.textname}_{large_num:04d}_{small_chunk_index:04d}.txt"
            new_path = paths.small_chunks_dir / new_name
            shutil.move(small_chunk_path, new_path)

    # --- 清理工作 ---
    logger.info("--- 阶段2: 小文件块分割完成 ---")
    paths.clean_temp_dirs()
    logger.info(f"已清理所有临时文件: {paths.task_temp_dir}")
    logger.info(f"流程完成！最终文件位于: {paths.small_chunks_dir}")


def main0_0(paths: PathManager, config: dict, logger):
    """
    文本分割流程的主入口点。
    """
    logger.info("--- Step 0_0: 文本分割流程启动 ---")

    # 从配置中获取参数
    splitting_config = config['processing']['splitting']
    large_size = splitting_config['large_chunk_size']
    small_size = splitting_config['small_chunk_size']

    if not paths.source_file.exists():
        logger.error(f"启动失败: 源文件 {paths.source_file} 不存在。")
        return

    # 处理大块切割
    if paths.large_chunks_dir.exists() and any(paths.large_chunks_dir.iterdir()):
        logger.warning(f"目录 {paths.large_chunks_dir} 已存在且非空，跳过大块分割。")
    else:
        logger.info(f"正在创建大块文件 -> {paths.large_chunks_dir}")
        paths.large_chunks_dir.mkdir(exist_ok=True)
        split_novel_smart(str(paths.source_file), str(paths.large_chunks_dir), target_size=large_size)

    # 2. 处理小块切割 (二次分割)
    if paths.small_chunks_dir.exists() and any(paths.small_chunks_dir.iterdir()):
        logger.warning(f"目录 {paths.small_chunks_dir} 已存在且非空，跳过小块分割。")
    else:
        split_twice(paths, config, logger)

    logger.info("--- Step 0_0: 文本分割流程完成 ---")