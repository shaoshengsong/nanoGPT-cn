# ==============================
# ChatGLM 原生分词器 中文数据预处理脚本
# 功能：将本地中文txt文本 → 分词 → 生成 nanoGPT 可用的 bin 数据集
# 依赖：ChatGLM 原生 SPTokenizer，不依赖 transformers 库
# 适配词表大小：64794（可补齐为 64832 用于 nanoGPT 加速）
# ==============================

import os
from tqdm import tqdm
import numpy as np

# 添加 chatglm3-6b 模型目录到Python路径，用于导入本地分词器
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'chatglm3-6b'))

# 导入ChatGLM极简版SentencePiece分词器
try:
    from tokenization_chatglm_simple import SPTokenizer
    print("成功导入 SPTokenizer")
except ImportError as e:
    print(f"导入 SPTokenizer 失败：{e}")
    print("请确保 chatglm3-6b 文件夹存在且包含 tokenization_chatglm_simple.py")
    exit(1)

# ==============================
# 配置：ChatGLM 分词器模型文件路径
# ==============================
tokenizer_model_path = os.path.join(os.path.dirname(__file__), '..', '..', 'chatglm3-6b', 'tokenizer.model')

def load_tokenizer(model_path):
    """
    加载 ChatGLM 原生 SentencePiece 分词器
    Args:
        model_path: tokenizer.model 文件路径
    Returns:
        加载完成的分词器实例
    """
    if not os.path.exists(model_path):
        print(f"错误：tokenizer.model 文件不存在于 {model_path}")
        print("请确保已下载 chatglm3-6b 模型文件")
        exit(1)
    
    tokenizer = SPTokenizer(model_path)
    print(f"Tokenizer 加载成功！")
    print(f"  词汇量: {tokenizer.n_words:,}")  # ChatGLM词表大小：64794
    print(f"  BOS token ID: {tokenizer.bos_id}")
    print(f"  EOS token ID: {tokenizer.eos_id}")
    print(f"  PAD token ID: {tokenizer.pad_id}")
    return tokenizer

def process_text(text, tokenizer):
    """
    文本编码：将原始文本转为token ID序列
    规则：不自动添加特殊token，编码完成后手动追加EOS结束符
    Args:
        text: 原始文本字符串
        tokenizer: 分词器实例
    Returns:
        token ID 列表
    """
    # 纯文本编码，不添加开始/结束符
    ids = tokenizer.encode(text, bos=False, eos=False)
    # 统一添加EOS结束符（nanoGPT训练必需）
    ids.append(tokenizer.eos_id)
    return ids

if __name__ == '__main__':
    # 当前脚本所在目录（数据存放目录）
    data_dir = os.path.dirname(__file__)
    
    # 加载分词器
    print("=" * 60)
    print("正在加载 ChatGLM 原生 SPTokenizer...")
    print("=" * 60)
    tokenizer = load_tokenizer(tokenizer_model_path)
    
    # 扫描当前目录下所有 .txt 中文文本文件
    text_files = []
    for filename in os.listdir(data_dir):
        if filename.endswith('.txt'):
            text_files.append(os.path.join(data_dir, filename))
    
    print(f"\n找到 {len(text_files)} 个中文文本文件:")
    for f in text_files:
        print(f"  - {os.path.basename(f)}")
    
    # 读取并合并所有文本内容
    all_text = ""
    for file_path in tqdm(text_files, desc='读取文件'):
        with open(file_path, 'r', encoding='utf-8') as f:
            all_text += f.read() + "\n"
    
    print(f"\n总文本长度：{len(all_text):,} 字符")
    
    # 对全部文本进行分词编码
    print("\n正在分词...")
    all_ids = process_text(all_text, tokenizer)
    print(f"分词完成！总 token 数：{len(all_ids):,}")
    
    # 数据集划分：90%训练集，10%验证集
    split_idx = int(len(all_ids) * 0.9)
    train_ids = all_ids[:split_idx]
    val_ids = all_ids[split_idx:]
    
    print(f"\n数据集分割:")
    print(f"  训练集：{len(train_ids):,} tokens")
    print(f"  验证集：{val_ids.shape if isinstance(val_ids, np.ndarray) else len(val_ids):,} tokens")

    # ==============================
    # 数据类型说明：
    # np.uint16 可支持最大 65535 的token ID
    # ChatGLM词表 64794 / 补齐后64832 均在范围内，安全可用
    # ==============================
    dtype = np.uint16
    
    # 保存训练集为二进制文件（nanoGPT标准格式）
    train_filename = os.path.join(data_dir, 'train.bin')
    train_arr = np.memmap(train_filename, dtype=dtype, mode='w+', shape=(len(train_ids),))
    train_arr[:] = train_ids
    train_arr.flush()
    print(f"\n训练集已保存到 {train_filename}")
    
    # 保存验证集为二进制文件
    val_filename = os.path.join(data_dir, 'val.bin')
    val_arr = np.memmap(val_filename, dtype=dtype, mode='w+', shape=(len(val_ids),))
    val_arr[:] = val_ids
    val_arr.flush()
    print(f"验证集已保存到 {val_filename}")
    
    # 保存数据集元信息（用于nanoGPT加载配置）
    meta = {
        'vocab_size': tokenizer.n_words,       # 真实词表大小：64794
        'tokenizer_type': 'chatglm_sp',
        'eos_token_id': tokenizer.eos_id,
        'bos_token_id': tokenizer.bos_id,
        'pad_token_id': tokenizer.pad_id,
        'nanoGPT_vocab_size': 64832,  # 推荐nanoGPT使用：64794补齐64倍数（加速训练）
    }
    meta_filename = os.path.join(data_dir, 'meta.pkl')
    import pickle
    with open(meta_filename, 'wb') as f:
        pickle.dump(meta, f)
    print(f"元信息已保存到 {meta_filename}")
    
    # 最终统计输出
    print("\n" + "=" * 60)
    print("=== 数据预处理完成 ===")
    print("=" * 60)
    print(f"ChatGLM 原生词表大小：{tokenizer.n_words:,}")
    print(f"nanoGPT 推荐词表大小：64832（64的倍数，GPU训练加速）")
    print(f"训练集 tokens: {len(train_ids):,}")
    print(f"验证集 tokens: {len(val_ids):,}")
    print(f"总文本字符数：{len(all_text):,}")
    print(f"字符Token比：{len(all_ids) / len(all_text):.2f} tokens/字符")
    print("=" * 60)