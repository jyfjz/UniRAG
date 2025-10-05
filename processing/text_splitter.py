import os
import re
import shutil
from glob import glob
from transformers import AutoTokenizer

# 初始化分词器
tokenizer = AutoTokenizer.from_pretrained("../deepseek_tokenizer")


def split_novel_smart(input_path, output_dir, target_size=20000, tolerance=0.1):
    """
    智能分割小说文本，保持句子完整性
    参数：
    target_size: 目标字数 (默认20000)
    tolerance: 允许浮动比例 (默认±10%)
    """
    os.makedirs(output_dir, exist_ok=True)

    with open(input_path, 'r', encoding='utf-8') as f:
        text = f.read()

    min_size = int(target_size * (1 - tolerance))
    max_size = int(target_size * (1 + tolerance))

    sentences = sentence_splitter(text)
    print(f"切割为 {len(sentences)} 个句子片段")
    encoded_sentences = [tokenizer.tokenize(sentence) for sentence in sentences]
    print(f"句子已编码为Token")

    chunk = []
    current_size = 0
    chunk_num = 1

    for sentence, encoded_sentence in zip(sentences, encoded_sentences):
        encoded_sentence_size = len(encoded_sentence)

        if current_size + encoded_sentence_size > max_size and chunk:
            write_chunk("".join(chunk), chunk_num, output_dir, current_size)
            chunk_num += 1
            chunk = []
            current_size = 0

        if encoded_sentence_size > max_size:
            if chunk:
                write_chunk("".join(chunk), chunk_num, output_dir, current_size)
                chunk_num += 1
                chunk = []
                current_size = 0
            write_chunk(sentence, chunk_num, output_dir, encoded_sentence_size)
            chunk_num += 1
        else:
            chunk.append(sentence)
            current_size += encoded_sentence_size

    if chunk:
        write_chunk("".join(chunk), chunk_num, output_dir, current_size)


def sentence_splitter(text):
    """增强型中英文分句器，优化处理英文缩写问题，并改为生成器"""
    # 处理包含对话的特殊情况（中文部分）
    dialog_pattern = r'(?<=[。！？…])(?=「|“|【|《|‘)'
    text = re.sub(dialog_pattern, '\n', text)

    # 英文缩写保护，避免误拆，似乎没用，因此注释掉，有特殊情况再处理
    # abbreviations = r'\b(?:Mr|Mrs|Dr|Jr|Sr|vs|etc|i\.e|e\.g|U\.S)\.'
    # text = re.sub(fr'({abbreviations})\s', r'\1<SPLIT>', text)

    # 句子结束的标记（中文和英文标点结合）
    sentence_endings = r'([。！？?！](?:」|”|）|》)?|(?<!\w\.\w)(?<![A-Z][a-z]\.)(?<=\w\.)\s+(?=[A-Z])|!|\"\'\）]|\?\")'

    # 使用 re.split 进行初步分割
    split_sentences = re.split(sentence_endings, text)

    return split_sentences


def find_best_split(chunk_text, current_size, min_size, max_size):
    """智能寻找最佳分割点，支持中英文混合"""
    # 优先寻找段落分隔
    last_paragraph = chunk_text.rfind('\n\n')
    if last_paragraph != -1 and last_paragraph > min_size:
        return last_paragraph + 2

    # 中英文句子结束标记，包含中文和英文的标点符号
    sentence_end_markers = ['。', '！', '？', '.', '!', '?', '…']

    # 查找最近的句子结束点
    for pos in range(len(chunk_text) - 1, min_size - 1, -1):
        if chunk_text[pos] in sentence_end_markers:
            # 对于英文文本，检查是否有后续的标点组合
            if pos < len(chunk_text) - 1 and chunk_text[pos + 1] in ['”', '’', '」']:  # 中文引号的组合
                return pos + 2
            # 如果是英文句号，可能后面会有引号、括号等符号
            if chunk_text[pos] == '.' and pos < len(chunk_text) - 1 and chunk_text[pos + 1] in ['"', "'", ')']:
                return pos + 2
            # 返回当前位置后一个字符的位置作为切割点
            return pos + 1

    # 如果没有找到合适的分割点，则强制在max_size处分割
    return min(len(chunk_text), max_size)


def handle_oversized_sentence(sentence, output_dir, chunk_num, target_size):
    """处理超长句子（超过max_size的1.2倍）"""
    print(f"发现超长句子，原文字数为：（{len(sentence)}字），启动特殊处理...")
    # 按逗号分割作为保底策略
    parts = re.split(r'([，,])', sentence)
    parts = [parts[i] + parts[i + 1] for i in range(0, len(parts) - 1, 2)]

    sub_chunk = []
    sub_size = 0
    for part in parts:
        if sub_size + len(part) > target_size:
            write_chunk("".join(sub_chunk), chunk_num, output_dir)
            chunk_num += 1
            sub_chunk = []
            sub_size = 0
        sub_chunk.append(part)
        sub_size += len(part)
    if sub_chunk:
        write_chunk("".join(sub_chunk), chunk_num, output_dir)
        chunk_num += 1
    return chunk_num


def write_chunk(content, chunk_num, output_dir, token_count):
    """写入文件"""
    if not content.strip():
        return
    filename = os.path.join(output_dir, f'chunk_{chunk_num:04d}.txt')
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f'生成文件: {os.path.basename(filename)} [Tokens: {token_count}]')
