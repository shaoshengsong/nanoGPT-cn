# 使用 ChatGLM 原生 SPTokenizer 处理中文数据
# 直接使用本地 chatglm3-6b 文件夹下的分词器，不依赖 transformers 库

import os
from tqdm import tqdm
import numpy as np

# 添加 chatglm3-6b 目录到路径，以便导入 SPTokenizer
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'chatglm3-6b'))

# 直接导入简化版 SPTokenizer（不依赖 transformers）
try:
    from tokenization_chatglm_simple import SPTokenizer
    print("成功导入 SPTokenizer")
except ImportError as e:
    print(f"导入 SPTokenizer 失败：{e}")
    print("请确保 chatglm3-6b 文件夹存在且包含 tokenization_chatglm_simple.py")
    exit(1)

# ChatGLM 分词器路径
tokenizer_model_path = os.path.join(os.path.dirname(__file__), '..', '..', 'chatglm3-6b', 'tokenizer.model')

def load_tokenizer(model_path):
    """
    加载 ChatGLM 原生 SPTokenizer
    """
    if not os.path.exists(model_path):
        print(f"错误：tokenizer.model 文件不存在于 {model_path}")
        print("请确保已下载 chatglm3-6b 模型文件")
        exit(1)
    
    tokenizer = SPTokenizer(model_path)
    print(f"Tokenizer 加载成功！")
    print(f"  词汇量: {tokenizer.n_words:,}")
    print(f"  BOS token ID: {tokenizer.bos_id}")
    print(f"  EOS token ID: {tokenizer.eos_id}")
    print(f"  PAD token ID: {tokenizer.pad_id}")
    return tokenizer

def process_text(text, tokenizer):
    """
    使用 SPTokenizer 编码文本
    返回 token IDs 列表
    """
    # 使用 SPTokenizer 编码，不添加特殊 tokens
    ids = tokenizer.encode(text, bos=False, eos=False)
    # 添加结束符 (ChatGLM 使用 eos_token_id = 2)
    ids.append(tokenizer.eos_id)
    return ids

if __name__ == '__main__':
    # 数据目录
    data_dir = os.path.dirname(__file__)
    
    # 加载本地 SPTokenizer
    print("=" * 60)
    print("正在加载 ChatGLM 原生 SPTokenizer...")
    print("=" * 60)
    tokenizer = load_tokenizer(tokenizer_model_path)
    
    # 读取所有中文文本文件
    text_files = []
    for filename in os.listdir(data_dir):
        if filename.endswith('.txt'):
            text_files.append(os.path.join(data_dir, filename))
    
    print(f"\n找到 {len(text_files)} 个中文文本文件:")
    for f in text_files:
        print(f"  - {os.path.basename(f)}")
    
    # 合并所有文本
    all_text = ""
    for file_path in tqdm(text_files, desc='读取文件'):
        with open(file_path, 'r', encoding='utf-8') as f:
            all_text += f.read() + "\n"
    
    print(f"\n总文本长度：{len(all_text):,} 字符")
    
    # 分词
    print("\n正在分词...")
    all_ids = process_text(all_text, tokenizer)
    print(f"分词完成！总 token 数：{len(all_ids):,}")
    
    # 分割训练集和验证集 (90% 训练，10% 验证)
    split_idx = int(len(all_ids) * 0.9)
    train_ids = all_ids[:split_idx]
    val_ids = all_ids[split_idx:]
    
    print(f"\n数据集分割:")
    print(f"  训练集：{len(train_ids):,} tokens")
    print(f"  验证集：{len(val_ids):,} tokens")
    
    # 保存为二进制文件
    dtype = np.uint16  # ChatGLM vocab_size = 151328 < 2^16
    
    # 保存训练集
    train_filename = os.path.join(data_dir, 'train.bin')
    train_arr = np.memmap(train_filename, dtype=dtype, mode='w+', shape=(len(train_ids),))
    train_arr[:] = train_ids
    train_arr.flush()
    print(f"\n训练集已保存到 {train_filename}")
    
    # 保存验证集
    val_filename = os.path.join(data_dir, 'val.bin')
    val_arr = np.memmap(val_filename, dtype=dtype, mode='w+', shape=(len(val_ids),))
    val_arr[:] = val_ids
    val_arr.flush()
    print(f"验证集已保存到 {val_filename}")
    
    # 保存 meta 信息
    meta = {
        'vocab_size': tokenizer.n_words,
        'tokenizer_type': 'chatglm_sp',
        'eos_token_id': tokenizer.eos_id,
        'bos_token_id': tokenizer.bos_id,
        'pad_token_id': tokenizer.pad_id,
    }
    meta_filename = os.path.join(data_dir, 'meta.pkl')
    import pickle
    with open(meta_filename, 'wb') as f:
        pickle.dump(meta, f)
    print(f"元信息已保存到 {meta_filename}")
    
    # 打印统计信息
    print("\n" + "=" * 60)
    print("=== 数据统计 ===")
    print("=" * 60)
    print(f"词汇量：{tokenizer.n_words:,}")
    print(f"训练集 tokens: {len(train_ids):,}")
    print(f"验证集 tokens: {len(val_ids):,}")
    print(f"文本字符数：{len(all_text):,}")
    print(f"平均每个字符对应 {len(all_ids) / len(all_text):.2f} 个 tokens")
    print("=" * 60)
