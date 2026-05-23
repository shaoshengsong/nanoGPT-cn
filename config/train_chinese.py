# 老舍数据集训练配置
# 基于 ChatGLM 分词器

out_dir = 'out-laoshe'
eval_interval = 1000
log_interval = 10
eval_iters = 100
eval_only = False
always_save_checkpoint = True
init_from = 'scratch'

# wandb logging
wandb_log = False
wandb_project = 'nanogpt-laoshe'
wandb_run_name = 'chatglm-tokenizer'

# data
dataset = 'laoshe'  # 对应 data/laoshe 目录
gradient_accumulation_steps = 4
batch_size = 8
block_size = 64  # 当前数据集较小，使用较小的序列长度

# model
n_layer = 6
n_head = 8
n_embd = 512
dropout = 0.1
bias = False

# adamw optimizer
learning_rate = 3e-4
max_iters = 100000
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0

# learning rate decay
decay_lr = True
warmup_iters = 1000
lr_decay_iters = 100000
min_lr = 3e-5

# system
device = 'cuda'
dtype = 'float32'
compile = False
