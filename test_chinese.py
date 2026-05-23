# 测试 ChatGLM 原生 SPTokenizer 和数据加载
# 不依赖 transformers 库，直接使用 chatglm3-6b 文件夹下的 SPTokenizer

import os
import pickle
import numpy as np
import torch

# 添加 chatglm3-6b 目录到路径
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'chatglm3-6b'))

# 1. 测试本地 SPTokenizer
print("=" * 60)
print("测试 1: ChatGLM 原生 SPTokenizer")
print("=" * 60)

try:
    from tokenization_chatglm_simple import SPTokenizer
    
    # 加载本地 tokenizer
    tokenizer_model_path = os.path.join(os.path.dirname(__file__), 'chatglm3-6b', 'tokenizer.model')
    tokenizer = SPTokenizer(tokenizer_model_path)
    
    test_text = "济南的冬天是响晴的。"
    ids = tokenizer.encode(test_text, bos=False, eos=False)
    
    print(f"测试文本：{test_text}")
    print(f"Token IDs: {ids}")
    print(f"Token 数量：{len(ids)}")
    print(f"词汇量：{tokenizer.n_words:,}")
    print(f"EOS token ID: {tokenizer.eos_id}")
    
    # 测试解码
    decoded = tokenizer.decode(ids)
    print(f"解码结果：{decoded}")
    
except Exception as e:
    print(f"分词器测试失败：{e}")
    import traceback
    traceback.print_exc()

# 2. 测试数据文件
print("\n" + "=" * 60)
print("测试 2: 数据文件")
print("=" * 60)

data_dir = os.path.join(os.path.dirname(__file__), 'data', 'laoshe')

# 检查文件是否存在
files_to_check = ['train.bin', 'val.bin', 'meta.pkl']
for filename in files_to_check:
    filepath = os.path.join(data_dir, filename)
    if os.path.exists(filepath):
        print(f"✓ {filename} 存在")
    else:
        print(f"✗ {filename} 不存在")

# 读取 meta 信息
meta_path = os.path.join(data_dir, 'meta.pkl')
if os.path.exists(meta_path):
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    print(f"\n元信息:")
    for key, value in meta.items():
        print(f"  {key}: {value}")

# 测试数据加载
train_path = os.path.join(data_dir, 'train.bin')
if os.path.exists(train_path):
    print(f"\n训练集信息:")
    data = np.memmap(train_path, dtype=np.uint16, mode='r')
    print(f"  总 tokens: {len(data):,}")
    print(f"  数据类型：{data.dtype}")
    
    # 随机读取一段数据
    block_size = 512
    if len(data) >= block_size:
        ix = torch.randint(len(data) - block_size, (1,))
        x = torch.from_numpy((data[ix:ix+block_size]).astype(np.int64))
        print(f"\n  随机数据测试:")
        print(f"  Shape: {x.shape}")
        print(f"  前 20 个 tokens: {x[:20].tolist()}")
        
        # 测试解码
        try:
            decoded = tokenizer.decode(x[:20].tolist())
            print(f"  解码前 20 个 tokens: {decoded}")
        except:
            print("  解码测试跳过（tokenizer 未加载）")
    else:
        print(f"  数据量不足 ({len(data)} tokens < {block_size} block_size)，跳过随机测试")

print("\n" + "=" * 60)
print("测试完成！")
print("=" * 60)
