"""
从训练好的模型中生成文本样本

python sample.py --out_dir=out-laoshe --dataset=laoshe --start "济南的冬天" --num_samples=2

"""

import os
import pickle
from contextlib import nullcontext
import torch
import tiktoken
from model import GPTConfig, GPT

# -----------------------------------------------------------------------------
# 模型初始化配置
init_from = 'resume'  # 初始化方式：'resume'从保存的模型加载，或 'gpt2*' 使用预训练模型
out_dir = 'out-wudaocorpus'  # 模型输出目录（如 'out-wudaocorpus', 'out-laoshe', 'out'）
checkpoint_path = ''  # 指定的checkpoint文件路径（如 'ckpt_epoch0_iter1000.pt'），留空则使用最新模型
dataset = 'wudaocorpus'  # 数据集名称（用于加载正确的tokenizer）
start = "\n"  # 起始文本，也可以使用文件格式：'FILE:prompt.txt'
num_samples = 10  # 生成的样本数量
max_new_tokens = 500  # 每个样本生成的最大token数
temperature = 0.8  # 温度系数，1.0=不变，<1.0=更确定性，>1.0=更随机
top_k = 200  # 只保留前k个最可能的token，其他设为0概率
seed = 1337  # 随机种子
device = 'cuda'  # 设备类型：'cpu'、'cuda'、'cuda:0'、'cuda:1'等
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'  # 数据类型
compile = False  # 是否使用PyTorch 2.0编译加速
exec(open('configurator.py').read())  # 从命令行或配置文件覆盖参数
# -----------------------------------------------------------------------------

# 设置随机种子
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
# 允许在矩阵运算中使用TF32格式
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
# 确定设备类型
device_type = 'cuda' if 'cuda' in device else 'cpu'
# 数据类型映射
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
# 自动混合精度上下文
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# 加载模型
checkpoint = None
if init_from == 'resume':
    # 从保存的模型初始化
    if checkpoint_path:
        # 使用指定的checkpoint文件
        ckpt_path = os.path.join(out_dir, checkpoint_path)
    else:
        # 使用最新的checkpoint
        ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    
    if not os.path.exists(ckpt_path):
        # 如果指定路径不存在，尝试直接查找
        if checkpoint_path and os.path.exists(checkpoint_path):
            ckpt_path = checkpoint_path
        else:
            raise FileNotFoundError(f"Checkpoint文件未找到: {ckpt_path}")
    
    print(f"从 {ckpt_path} 加载模型...")
    checkpoint = torch.load(ckpt_path, map_location=device)
    gptconf = GPTConfig(**checkpoint['model_args'])
    model = GPT(gptconf)
    state_dict = checkpoint['model']
    # 移除可能存在的前缀
    unwanted_prefix = '_orig_mod.'
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
elif init_from.startswith('gpt2'):
    # 从预训练的GPT-2模型初始化
    model = GPT.from_pretrained(init_from, dict(dropout=0.0))

# 设置模型为评估模式并移动到指定设备
model.eval()
model.to(device)
if compile:
    model = torch.compile(model)  # 需要PyTorch 2.0（可选）

# 加载tokenizer
load_meta = False
meta_path = None

# 优先使用命令行指定的dataset，其次从checkpoint配置中获取
dataset_name = dataset  # 使用命令行参数
if init_from == 'resume' and 'config' in checkpoint and not dataset_name:
    # 如果命令行未指定，从配置中获取数据集名称
    dataset_name = checkpoint['config'].get('dataset', 'wudaocorpus')

# 尝试加载数据集的meta文件
candidate_path = os.path.join('data', dataset_name, 'meta.pkl')
if os.path.exists(candidate_path):
    meta_path = candidate_path
    load_meta = True

if load_meta:
    print(f"从 {meta_path} 加载元数据...")
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    # 检查是否为ChatGLM SPTokenizer数据集
    if 'tokenizer_type' in meta and meta['tokenizer_type'] == 'chatglm_sp':
        print("使用ChatGLM SPTokenizer...")
        # 加载ChatGLM tokenizer
        import sys
        sys.path.append('chatglm3-6b')
        from tokenization_chatglm_simple import SPTokenizer
        tokenizer = SPTokenizer('chatglm3-6b/tokenizer.model')
        encode = lambda s: tokenizer.encode(s, bos=False, eos=False)
        decode = lambda l: tokenizer.decode(l)
    elif 'stoi' in meta and 'itos' in meta:
        # 传统的字符级编码
        print("使用字符级编码...")
        stoi, itos = meta['stoi'], meta['itos']
        encode = lambda s: [stoi[c] for c in s]
        decode = lambda l: ''.join([itos[i] for i in l])
    else:
        # 默认使用GPT-2编码
        print("找到meta.pkl但缺少stoi/itos，使用GPT-2编码...")
        enc = tiktoken.get_encoding("gpt2")
        encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
        decode = lambda l: enc.decode(l)
else:
    # 默认使用GPT-2编码
    print("未找到meta.pkl，使用GPT-2编码...")
    enc = tiktoken.get_encoding("gpt2")
    encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
    decode = lambda l: enc.decode(l)

# 编码起始文本
if start.startswith('FILE:'):
    with open(start[5:], 'r', encoding='utf-8') as f:
        start = f.read()
start_ids = encode(start)
x = (torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...])

# 运行文本生成
with torch.no_grad():
    with ctx:
        for k in range(num_samples):
            y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
            print(decode(y[0].tolist()))
            print('---------------')
            
            
            
            