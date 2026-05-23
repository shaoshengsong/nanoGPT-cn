# nanoGPT-cn

构建中文版的 nanoGPT

## 项目结构

```
nanoGPT-cn/
├── model.py                 # GPT 模型定义
├── train.py                 # 训练脚本
├── sample.py                # 文本生成脚本
├── test_chinese.py          # 中文分词器测试
├── configurator.py          # 配置管理
├── chatglm3-6b/             # ChatGLM 分词器
│   ├── tokenization_chatglm_simple.py
│   └── tokenizer.model
├── config/                  # 训练配置
│   ├── train_chinese.py      # 中文训练配置（老舍数据集）
│   └── ...
├── data/                    # 数据集
│   └── laoshe/              # 老舍作品数据集
└── bench.py                 # 性能测试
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

### 1. 准备数据

使用老舍作品数据集：
```bash
cd data/laoshe
python prepare.py
```

这会生成 `train.bin`、`val.bin` 和 `meta.pkl` 文件。

### 2. 训练模型

使用中文配置训练：
```bash
python train.py config/train_chinese.py
```

单 GPU 训练：
```bash
python train.py --batch_size=8 --compile=False config/train_chinese.py
```

多 GPU 分布式训练：
```bash
torchrun --standalone --nproc_per_node=8 train.py config/train_chinese.py
```

### 3. 生成文本

```bash
python sample.py
```

## 配置说明

主要配置参数（参考 `config/train_chinese.py`）：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `dataset` | 数据集名称 | `laoshe` |
| `block_size` | 序列长度 | 64 |
| `batch_size` | 批次大小 | 8 |
| `n_layer` | Transformer 层数 | 6 |
| `n_head` | 注意力头数 | 8 |
| `n_embd` | 嵌入维度 | 512 |
| `learning_rate` | 学习率 | 3e-4 |
| `max_iters` | 最大迭代次数 | 100000 |



## 使用自定义数据集

1. 在 `data/` 目录下创建数据集文件夹
2. 创建 `prepare.py` 脚本，参考 `data/laoshe/prepare.py`
3. 运行数据准备脚本生成二进制文件
4. 创建对应的训练配置文件

## 测试分词器

```bash
python test_chinese.py
```

