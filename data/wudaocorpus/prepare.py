"""
WuDaoCorpus2.0 数据集预处理脚本

功能：将大规模JSON格式的中文数据集转换为训练所需的二进制token文件
"""

import os
import sys
import json
import pickle
import numpy as np
import ijson
import gc
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

# ===================== 配置参数 =====================
# ChatGLM tokenizer所在目录
CHATGLM_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'chatglm3-6b')

# 原始数据根目录
DATA_ROOT = "/media/user/data/WuDaoCorpus2.0/"

# 输出目录（当前脚本所在目录）
OUTPUT_DIR = os.path.dirname(__file__)

# 训练集/验证集划分比例
TRAIN_RATIO = 0.9

# 文本长度过滤阈值
MIN_TEXT_LEN = 10    # 最小文本长度，过滤过短文本
MAX_TEXT_LEN = 200000  # 最大文本长度，避免超长文本导致内存问题

# 处理参数
BATCH_SIZE = 10     # 每批处理的文件数量
PROCESS_NUM = 16    # 并行进程数
DTYPE = np.uint16   # token数据类型，uint16支持65536个token
# ========================================================

# 全局tokenizer实例（在子进程中初始化）
tokenizer = None

def init_worker():
    """
    初始化子进程环境
    
    在每个子进程启动时调用，负责加载ChatGLM tokenizer
    由于多进程环境下无法共享tokenizer实例，需在每个进程中独立初始化
    """
    global tokenizer
    sys.path.append(CHATGLM_DIR)
    from tokenization_chatglm_simple import SPTokenizer
    tokenizer = SPTokenizer(os.path.join(CHATGLM_DIR, "tokenizer.model"))

def process_file_stream(file_path):
    """
    流式解析单个JSON文件
    
    使用ijson库进行流式解析，每次只读取一条数据，避免加载整个大文件到内存
    适用于处理GB级别的大型JSON文件
    
    参数：
        file_path: str - JSON文件的完整路径
    
    返回：
        list - 该文件所有文本编码后的token列表
    """
    tokens = []
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            # ijson.items返回流式迭代器，逐条读取JSON数组中的元素
            for item in ijson.items(f, ''):
                for data in item:
                    try:
                        # 拼接标题和内容，标题与内容之间用两个换行分隔
                        text = f"{data.get('title','')}\n\n{data.get('content','')}".strip()
                        
                        # 过滤长度不符合要求的文本
                        if MIN_TEXT_LEN <= len(text) <= MAX_TEXT_LEN:
                            # 使用ChatGLM tokenizer编码文本
                            ids = tokenizer.encode(text, bos=False, eos=False)
                            # 添加结束符
                            ids.append(tokenizer.eos_id)
                            tokens.extend(ids)
                    except Exception:
                        # 单条数据解析失败，跳过继续处理下一条
                        continue
    except Exception as e:
        # 文件读取失败，返回已处理的token（可能为空）
        pass
    return tokens

def get_json_files():
    """
    扫描数据目录，获取所有JSON文件路径
    
    返回：
        list - 所有JSON文件的完整路径列表
    """
    files = []
    for root, _, names in os.walk(DATA_ROOT):
        for name in names:
            if name.lower().endswith('.json'):
                files.append(os.path.join(root, name))
    return files

def save_batch(tokens, batch_idx):
    """
    将一批token保存为临时文件
    
    参数：
        tokens: list - 需要保存的token列表
        batch_idx: int - 批次序号
    
    返回：
        int - 保存的token数量
    """
    temp_path = os.path.join(OUTPUT_DIR, f"tmp_{batch_idx}.bin")
    np.array(tokens, dtype=DTYPE).tofile(temp_path)
    return len(tokens)

def merge_files(temp_files, total_tokens):
    """
    合并所有临时文件，生成最终的训练集和验证集
    
    参数：
        temp_files: list - 临时文件路径列表
        total_tokens: int - 总token数量
    """
    # 计算训练集和验证集的分割点
    split = int(total_tokens * TRAIN_RATIO)
    
    with open(os.path.join(OUTPUT_DIR, "train.bin"), 'wb') as f_tr, \
         open(os.path.join(OUTPUT_DIR, "val.bin"), 'wb') as f_val:
        
        current = 0  # 当前已写入的token数量
        for f in tqdm(temp_files, desc="合并文件"):
            # 读取临时文件内容
            data = np.fromfile(f, dtype=DTYPE)
            L = len(data)
            
            # 判断当前文件应写入训练集还是验证集
            if current + L <= split:
                # 全部写入训练集
                f_tr.write(data.tobytes())
            else:
                # 部分写入训练集，剩余写入验证集
                s = split - current
                f_tr.write(data[:s].tobytes())
                f_val.write(data[s:].tobytes())
            
            current += L
            # 保留临时文件供后续验证，如需清理可取消注释下行
            # os.remove(f)

if __name__ == "__main__":
    # 确保输出目录存在
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 获取所有JSON文件路径
    json_files = get_json_files()
    print(f"总文件数：{len(json_files)} | 批次大小：{BATCH_SIZE} | 进程数：{PROCESS_NUM}")

    # 初始化变量
    temp_files = []   # 临时文件路径列表
    total_tokens = 0  # 累计处理的token总数
    batch_idx = 0     # 当前批次序号

    print("\n开始流式分批处理...")
    
    # 按批次处理文件
    for i in range(0, len(json_files), BATCH_SIZE):
        batch_idx += 1
        # 获取当前批次的文件列表
        batch = json_files[i:i+BATCH_SIZE]
        
        # 使用多进程处理当前批次
        batch_tokens = []
        with Pool(processes=PROCESS_NUM, initializer=init_worker) as pool:
            # 使用imap保持结果顺序，tqdm显示进度
            for res in tqdm(pool.imap(process_file_stream, batch), 
                            total=len(batch), desc=f"批次 {batch_idx}"):
                batch_tokens.extend(res)
        
        # 保存当前批次的token到临时文件
        token_num = save_batch(batch_tokens, batch_idx)
        temp_files.append(os.path.join(OUTPUT_DIR, f"tmp_{batch_idx}.bin"))
        total_tokens += token_num
        
        # 显式释放内存，避免内存累积
        del batch_tokens
        gc.collect()
        
        # 输出当前批次处理结果
        print(f"批次{batch_idx}完成 | 累计Token：{total_tokens:,}")

    # 合并所有临时文件
    print("\n合并文件...")
    merge_files(temp_files, total_tokens)

    # 保存元数据文件
    sys.path.append(CHATGLM_DIR)
    from tokenization_chatglm_simple import SPTokenizer
    tok = SPTokenizer(os.path.join(CHATGLM_DIR, "tokenizer.model"))
    with open(os.path.join(OUTPUT_DIR, "meta.pkl"), 'wb') as f:
        pickle.dump({
            "vocab_size": tok.n_words,  # 词汇表大小
            "eos_id": tok.eos_id,       # 结束符token ID
            "total": total_tokens       # 总token数量
        }, f)

    print(f"\n预处理完成！总Token数：{total_tokens:,}")
