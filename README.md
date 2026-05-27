# nanoGPT-cn

构建中文版的 nanoGPT

## 项目结构

```
nanoGPT-cn/
├── model.py                      # GPT 模型定义
├── train.py                      # 训练脚本
├── sample.py                     # 文本生成脚本
├── configurator.py               # 配置管理
├── chatglm3-6b/                  # ChatGLM 分词器
│   ├── tokenization_chatglm_simple.py
│   └── tokenizer.model
├── config/                       # 训练配置
│   ├── train_laoshe.py           # 老舍数据集训练配置
│   ├── train_wudaocorpus.py      # WuDaoCorpus数据集训练配置
│   └── train_shakespeare_char.py # Shakespeare训练配置
├── data/                         # 数据集
│   ├── laoshe/                   # 老舍作品数据集
│   │   ├── prepare.py
│   │   ├── train.bin
│   │   ├── val.bin
│   │   └── meta.pkl
│   └── wudaocorpus/              # WuDaoCorpus数据集
│       ├── prepare.py
│       ├── train.bin
│       ├── val.bin
│       └── meta.pkl
├── out-laoshe/                   # 老舍模型输出目录
├── out-wudaocorpus/              # WuDaoCorpus模型输出目录
├── tutorial_laoshe.md            # 老舍数据集教程
├── tutorial_wudaocorpus.md       # WuDaoCorpus数据集教程
└── README.md                     # 项目说明文档
```

## 主要特性

- **中文支持**：使用 ChatGLM3-6B 的 SentencePiece 分词器
- **轻量级**：无需 transformers 库依赖


## 依赖

- sentencepiece

安装依赖：
```bash
pip install sentencepiece
```

## 快速开始

### 数据集一：老舍作品集

适合训练具有文学风格的中文语言模型。

#### 1. 准备数据

```bash
cd data/laoshe
python prepare.py
```

这会生成 `train.bin`、`val.bin` 和 `meta.pkl` 文件。

#### 2. 训练模型

```bash
# 使用配置文件训练
python train.py config/train_laoshe.py

# 单GPU训练
python train.py --batch_size=32 --compile=False config/train_laoshe.py

# 多GPU分布式训练
torchrun --standalone --nproc_per_node=2 train.py config/train_laoshe.py
```

#### 3. 生成文本

```bash
# 使用最新模型
python sample.py --out_dir=out-laoshe --dataset=laoshe --start "济南的冬天"

# 使用指定的checkpoint
python sample.py --out_dir=out-laoshe --dataset=laoshe --checkpoint_path=ckpt_epoch2_end.pt --start "茶馆"
```

### 数据集二：WuDaoCorpus2.0

适合训练通用中文语言模型，数据规模约200GB。

#### 1. 准备数据

```bash
cd data/wudaocorpus
python prepare.py
```



#### 2. 训练模型

```bash
# 使用配置文件训练
$ python train.py config/train_wudaocorpus.py

# 多GPU分布式训练
DDP模式在4个GPU上运行示例：
$ torchrun --standalone --nproc_per_node=4 train.py config/train_wudaocorpus.py

DDP模式在2个节点共8个GPU上运行示例：
- 在主节点(IP: 123.456.123.456)运行：
$ torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 --master_addr=123.456.123.456 --master_port=1234 train.py config/train_wudaocorpus.py
- 在工作节点运行：
$ torchrun --nproc_per_node=8 --nnodes=2 --node_rank=1 --master_addr=123.456.123.456 --master_port=1234 train.py config/train_wudaocorpus.py
(如果集群没有Infiniband互联，添加 NCCL_IB_DISABLE=1)
```
#### 3. 生成文本

```bash
# 使用最新模型
python sample.py --out_dir=out-wudaocorpus --dataset=wudaocorpus --start "人工智能"

# 使用指定的checkpoint
python sample.py --out_dir=out-wudaocorpus --dataset=wudaocorpus --checkpoint_path=ckpt_epoch1_end.pt --start "深度学习"
```





## 使用自定义数据集

1. 在 `data/` 目录下创建数据集文件夹
2. 创建 `prepare.py` 脚本，参考 `data/laoshe/prepare.py`
3. 运行数据准备脚本生成二进制文件
4. 创建对应的训练配置文件

## 测试分词器

```bash
python test_chinese.py
```

