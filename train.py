"""
训练脚本：支持单GPU调试模式和分布式数据并行(DDP)训练模式

单GPU运行示例：
$ python train.py config/train_wudaocorpus.py --batch_size=32 --compile=False

DDP模式在4个GPU上运行示例：
$ torchrun --standalone --nproc_per_node=4 train.py config/train_wudaocorpus.py

DDP模式在2个节点共8个GPU上运行示例：
- 在主节点(IP: 123.456.123.456)运行：
$ torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 --master_addr=123.456.123.456 --master_port=1234 train.py config/train_wudaocorpus.py
- 在工作节点运行：
$ torchrun --nproc_per_node=8 --nnodes=2 --node_rank=1 --master_addr=123.456.123.456 --master_port=1234 train.py config/train_wudaocorpus.py
(如果集群没有Infiniband互联，添加 NCCL_IB_DISABLE=1)
"""

import os
import time
import math
import pickle
from contextlib import nullcontext

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

from model import GPTConfig, GPT

# -----------------------------------------------------------------------------
# 默认配置：用于训练GPT-2(124M)模型在WuDaoCorpus数据集上
# I/O配置
out_dir = 'out'                    # 输出目录
eval_interval = 2000               # 评估间隔（迭代次数）
log_interval = 1                   # 日志间隔（迭代次数）
eval_iters = 200                   # 评估时的迭代次数
eval_only = False                  # 是否仅进行评估
always_save_checkpoint = True      # 是否每次评估后都保存checkpoint
init_from = 'scratch'              # 初始化方式：'scratch'从头训练, 'resume'从checkpoint恢复, 'gpt2*'使用预训练模型
epochs = None                      # 训练的epoch数（如果设置，将覆盖max_iters）
save_every_epoch = True            # 是否在每个epoch结束时保存checkpoint
# wandb日志
wandb_log = False                  # 是否使用wandb日志
wandb_project = 'owt'              # wandb项目名称
wandb_run_name = 'gpt2'            # wandb运行名称
# 数据配置
dataset = 'wudaocorpus'            # 数据集名称
gradient_accumulation_steps = 5 * 8  # 梯度累积步数，用于模拟更大的batch size
batch_size = 12                    # 微批次大小（如果使用梯度累积，这是每个微批次的大小）
block_size = 1024                  # 上下文窗口大小
# 模型配置
n_layer = 12                       # Transformer层数
n_head = 12                        # 注意力头数
n_embd = 768                       # 嵌入维度
dropout = 0.0                      # dropout率（预训练用0，微调用0.1+）
bias = False                       # 是否在LayerNorm和Linear层使用偏置
# AdamW优化器配置
learning_rate = 6e-4               # 最大学习率
max_iters = 600000                 # 总训练迭代次数
weight_decay = 1e-1                # 权重衰减
beta1 = 0.9                        # AdamW的beta1参数
beta2 = 0.95                       # AdamW的beta2参数
grad_clip = 1.0                    # 梯度裁剪值（0表示禁用）
# 学习率衰减配置
decay_lr = True                    # 是否衰减学习率
warmup_iters = 2000                # 学习率预热步数
lr_decay_iters = 600000            # 学习率衰减步数（根据Chinchilla论文，应约等于max_iters）
min_lr = 6e-5                      # 最小学习率（根据Chinchilla论文，应约等于learning_rate/10）
# DDP配置
backend = 'nccl'                   # DDP后端：'nccl', 'gloo'等
# 系统配置
device = 'cuda'                    # 设备类型：'cpu', 'cuda', 'cuda:0', 'cuda:1'等，Mac上可尝试'mps'
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'  # 数据类型
compile = True                     # 是否使用PyTorch 2.0编译加速
# -----------------------------------------------------------------------------
# 获取所有配置键（不包含下划线开头的变量）
config_keys = [k for k,v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
exec(open('configurator.py').read())  # 从命令行或配置文件覆盖参数
config = {k: globals()[k] for k in config_keys}  # 保存配置用于日志
# -----------------------------------------------------------------------------

# 各种初始化、派生属性和I/O设置
ddp = int(os.environ.get('RANK', -1)) != -1  # 判断是否为DDP运行模式
if ddp:
    init_process_group(backend=backend)
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0  # 主进程负责日志、checkpoint保存等
    seed_offset = ddp_rank  # 每个进程使用不同的随机种子
    # 多个进程同时训练，按比例减少每个进程的梯度累积步数
    assert gradient_accumulation_steps % ddp_world_size == 0
    gradient_accumulation_steps //= ddp_world_size
else:
    # 非DDP模式，单GPU单进程运行
    master_process = True
    seed_offset = 0
    ddp_world_size = 1
# 计算每次迭代处理的token数
tokens_per_iter = gradient_accumulation_steps * ddp_world_size * batch_size * block_size
print(f"每次迭代处理的token数: {tokens_per_iter:,}")

# 创建输出目录
if master_process:
    os.makedirs(out_dir, exist_ok=True)
# 设置随机种子
torch.manual_seed(1337 + seed_offset)
# 允许在矩阵运算和卷积中使用TF32格式
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
# 确定设备类型
device_type = 'cuda' if 'cuda' in device else 'cpu'
# 数据类型映射
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
# 自动混合精度上下文
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# 简易数据加载器
data_dir = os.path.join('data', dataset)
def get_batch(split):
    """
    获取训练或验证数据批次
    
    参数：
        split: str - 'train'或'val'
    
    返回：
        x, y: tuple - 输入和目标token序列
    """
    # 每批次重新创建np.memmap以避免内存泄漏
    if split == 'train':
        data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
    else:
        data = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')
    # 随机选择起始位置
    ix = torch.randint(len(data) - block_size, (batch_size,))
    # 构建输入和目标序列
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    # 如果使用GPU，异步移动数据
    if device_type == 'cuda':
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y

# 初始化迭代次数、最佳验证损失和epoch数
iter_num = 0
best_val_loss = 1e9
epoch_num = 0

# 尝试从数据集获取词汇表大小
meta_path = os.path.join(data_dir, 'meta.pkl')
meta_vocab_size = None
if os.path.exists(meta_path):
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    meta_vocab_size = meta['vocab_size']
    print(f"找到词汇表大小: {meta_vocab_size} (来自 {meta_path})")

# 模型初始化
model_args = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd, block_size=block_size,
                  bias=bias, vocab_size=None, dropout=dropout)
if init_from == 'scratch':
    # 从头初始化新模型
    print("从头初始化新模型")
    # 确定从头训练的词汇表大小
    if meta_vocab_size is None:
        print("未找到词汇表大小，默认使用GPT-2的50304（50257向上取整以提高效率）")
    model_args['vocab_size'] = meta_vocab_size if meta_vocab_size is not None else 50304
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
elif init_from == 'resume':
    # 从checkpoint恢复训练
    print(f"从 {out_dir} 恢复训练")
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    checkpoint = torch.load(ckpt_path, map_location=device)
    checkpoint_model_args = checkpoint['model_args']
    # 强制这些配置属性保持一致，否则无法恢复训练
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
        model_args[k] = checkpoint_model_args[k]
    # 创建模型
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
    state_dict = checkpoint['model']
    # 修复state_dict中的键前缀问题
    unwanted_prefix = '_orig_mod.'
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    # 恢复迭代次数和最佳损失
    iter_num = checkpoint['iter_num']
    best_val_loss = checkpoint['best_val_loss']
    epoch_num = checkpoint.get('epoch_num', 0)
elif init_from.startswith('gpt2'):
    # 从OpenAI GPT-2预训练模型初始化
    print(f"从OpenAI GPT-2权重初始化: {init_from}")
    override_args = dict(dropout=dropout)
    model = GPT.from_pretrained(init_from, override_args)
    # 读取创建的配置参数，以便正确存储到checkpoint中
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
        model_args[k] = getattr(model.config, k)
# 如果指定的block_size小于模型的block_size，裁剪模型
if block_size < model.config.block_size:
    model.crop_block_size(block_size)
    model_args['block_size'] = block_size  # 确保checkpoint中有正确的值
model.to(device)

# 初始化GradScaler（如果使用float16数据类型）
scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))

# 创建优化器
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type)
if init_from == 'resume':
    optimizer.load_state_dict(checkpoint['optimizer'])
checkpoint = None  # 释放内存

# 编译模型（需要PyTorch 2.0）
if compile:
    print("编译模型中...（约需要1分钟）")
    unoptimized_model = model
    model = torch.compile(model)

# 将模型包装到DDP容器中
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])

# 用于在训练集或验证集上估计损失（使用多个批次以获得更准确的估计）
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with ctx:
                logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# 学习率衰减调度器（带预热的余弦衰减）
def get_lr(it):
    # 1) 线性预热阶段
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    # 2) 如果超过衰减步数，返回最小学习率
    if it > lr_decay_iters:
        return min_lr
    # 3) 在预热和衰减之间，使用余弦衰减
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # 系数范围0..1
    return min_lr + coeff * (learning_rate - min_lr)

# 初始化wandb日志
if wandb_log and master_process:
    import wandb
    wandb.init(project=wandb_project, name=wandb_run_name, config=config)

# 如果设置了epochs，计算epoch相关信息
train_data_path = os.path.join(data_dir, 'train.bin')
if os.path.exists(train_data_path):
    train_data_size = os.path.getsize(train_data_path) // 2  # 每个token占2字节(uint16)
    tokens_per_batch = batch_size * block_size * gradient_accumulation_steps * ddp_world_size
    iters_per_epoch = train_data_size // tokens_per_batch if tokens_per_batch > 0 else 1
else:
    iters_per_epoch = 1

# 如果设置了epochs，根据epochs计算max_iters
if epochs is not None:
    max_iters = epochs * iters_per_epoch
    print(f"训练 {epochs} 个epoch，每个epoch {iters_per_epoch} 次迭代，共 {max_iters} 次迭代")
else:
    # 计算max_iters对应的epoch数
    epochs = max_iters // iters_per_epoch
    print(f"训练 {max_iters} 次迭代，约等于 {epochs} 个epoch（每个epoch {iters_per_epoch} 次迭代）")

# 训练循环
X, Y = get_batch('train')  # 获取第一个批次
t0 = time.time()
local_iter_num = 0  # 进程生命周期内的迭代次数
raw_model = model.module if ddp else model  # 解包DDP容器
running_mfu = -1.0  # 移动因子利用率（用于监控训练效率）

while True:
    # 设置当前迭代的学习率
    lr = get_lr(iter_num) if decay_lr else learning_rate
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    # 在训练集/验证集上评估损失并保存checkpoint
    if iter_num % eval_interval == 0 and master_process:
        losses = estimate_loss()
        print(f"epoch {epoch_num} | iter {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        if wandb_log:
            wandb.log({
                "epoch": epoch_num,
                "iter": iter_num,
                "train/loss": losses['train'],
                "val/loss": losses['val'],
                "lr": lr,
                "mfu": running_mfu * 100,  # 转换为百分比
            })
        if losses['val'] < best_val_loss or always_save_checkpoint:
            best_val_loss = losses['val']
            if iter_num > 0:
                checkpoint = {
                    'model': raw_model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'model_args': model_args,
                    'iter_num': iter_num,
                    'epoch_num': epoch_num,
                    'best_val_loss': best_val_loss,
                    'config': config,
                }
                # 保存最新checkpoint（用于恢复训练）
                print(f"保存checkpoint到 {out_dir}")
                torch.save(checkpoint, os.path.join(out_dir, 'ckpt.pt'))
                
                # 保存带编号的checkpoint（用于推理时选择）
                checkpoint_path = os.path.join(out_dir, f'ckpt_epoch{epoch_num}_iter{iter_num}.pt')
                torch.save(checkpoint, checkpoint_path)
                print(f"保存checkpoint {checkpoint_path}")
    if iter_num == 0 and eval_only:
        break
    
    # 在每个epoch结束时保存checkpoint
    if save_every_epoch and master_process:
        next_epoch_num = (iter_num + 1) // iters_per_epoch
        if next_epoch_num > epoch_num:
            checkpoint = {
                'model': raw_model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'model_args': model_args,
                'iter_num': iter_num,
                'epoch_num': epoch_num,
                'best_val_loss': best_val_loss,
                'config': config,
            }
            # 保存epoch checkpoint
            epoch_checkpoint_path = os.path.join(out_dir, f'ckpt_epoch{epoch_num}_end.pt')
            torch.save(checkpoint, epoch_checkpoint_path)
            print(f"保存epoch checkpoint {epoch_checkpoint_path}")

    # 前向传播、反向传播和参数更新
    # 使用梯度累积模拟更大的batch size
    # 如果使用float16数据类型，使用GradScaler
    for micro_step in range(gradient_accumulation_steps):
        if ddp:
            # 在DDP训练中，只需要在最后一个micro step同步梯度
            model.require_backward_grad_sync = (micro_step == gradient_accumulation_steps - 1)
        with ctx:
            logits, loss = model(X, Y)
            loss = loss / gradient_accumulation_steps  # 缩放损失以适应梯度累积
        # 在GPU进行前向传播时，异步预取下一个批次
        X, Y = get_batch('train')
        # 反向传播（如果使用fp16，使用梯度缩放）
        scaler.scale(loss).backward()
    # 梯度裁剪
    if grad_clip != 0.0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    # 更新优化器和scaler（如果使用fp16）
    scaler.step(optimizer)
    scaler.update()
    # 立即清空梯度，释放内存
    optimizer.zero_grad(set_to_none=True)

    # 计时和日志
    t1 = time.time()
    dt = t1 - t0
    t0 = t1
    if iter_num % log_interval == 0 and master_process:
        # 获取损失值（注意：这是CPU-GPU同步点）
        # 放大损失以抵消之前的除法，近似真实总损失
        lossf = loss.item() * gradient_accumulation_steps
        if local_iter_num >= 5:  # 让训练循环稳定一下
            mfu = raw_model.estimate_mfu(batch_size * gradient_accumulation_steps, dt)
            running_mfu = mfu if running_mfu == -1.0 else 0.9 * running_mfu + 0.1 * mfu
        print(f"epoch {epoch_num} | iter {iter_num}: loss {lossf:.4f}, time {dt * 1000:.2f}ms, mfu {running_mfu * 100:.2f}%")
    iter_num += 1
    local_iter_num += 1
    epoch_num = iter_num // iters_per_epoch

    # 终止条件
    if iter_num > max_iters:
        break

# 清理DDP进程组
if ddp:
    destroy_process_group()