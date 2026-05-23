# 简化版 SPTokenizer - 不依赖 transformers 库
# 只保留 nanoGPT 需要的核心功能

import os
from typing import List
from sentencepiece import SentencePieceProcessor


class SPTokenizer:
    def __init__(self, model_path: str):
        # 加载 SentencePiece 模型
        assert os.path.isfile(model_path), f"Model file not found: {model_path}"
        self.sp_model = SentencePieceProcessor(model_file=model_path)

        # 基础词汇信息
        self.n_words: int = self.sp_model.vocab_size()
        self.bos_id: int = self.sp_model.bos_id()
        self.eos_id: int = self.sp_model.eos_id()
        self.unk_id: int = self.sp_model.unk_id()
        # SentencePiece 模型可能没有定义专门的 PAD token（返回 -1）
        # ChatGLM 使用 0 作为 PAD token ID
        self.pad_id: int = self.sp_model.pad_id() if self.sp_model.pad_id() != -1 else 0
        
        # 特殊 tokens（ChatGLM 扩展）- 检查是否已存在
        special_tokens = ["[MASK]", "[gMASK]", "[sMASK]", "sop", "eop", 
                         "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>"]
        self.special_tokens = {}
        self.index_special_tokens = {}
        
        for token in special_tokens:
            idx = self.sp_model.piece_to_id(token)
            if idx == self.unk_id:
                self.special_tokens[token] = self.n_words
                self.index_special_tokens[self.n_words] = token
                self.n_words += 1
            else:
                self.special_tokens[token] = idx
                self.index_special_tokens[idx] = token

    def encode(self, s: str, bos: bool = False, eos: bool = False) -> List[int]:
        """
        编码文本为 token IDs
        :param s: 输入文本
        :param bos: 是否添加 BOS token
        :param eos: 是否添加 EOS token
        :return: token IDs 列表
        """
        if isinstance(s, bytes):
            s = s.decode("utf-8")
        
        t = self.sp_model.encode(s)
        
        if bos:
            t = [self.bos_id] + t
        if eos:
            t = t + [self.eos_id]
        
        return t

    def decode(self, t: List[int]) -> str:
        """
        将 token IDs 解码为文本
        :param t: token IDs 列表
        :return: 解码后的文本
        """
        t = [x for x in t if x not in self.index_special_tokens]
        return self.sp_model.decode(t)

    def tokenize(self, s: str) -> List[str]:
        """
        将文本分词为 token 字符串列表
        :param s: 输入文本
        :return: token 字符串列表
        """
        return self.sp_model.EncodeAsPieces(s)

    def __len__(self) -> int:
        return self.n_words


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python tokenization_chatglm_simple.py <tokenizer_model_path>")
        sys.exit(1)
    
    tokenizer = SPTokenizer(sys.argv[1])
    print(f"词汇量: {tokenizer.n_words}")
    print(f"BOS ID: {tokenizer.bos_id}")
    print(f"EOS ID: {tokenizer.eos_id}")
    print(f"PAD ID: {tokenizer.pad_id}")
    print(f"UNK ID: {tokenizer.unk_id}")
    
    print("\n特殊 tokens:")
    for token, idx in tokenizer.special_tokens.items():
        print(f"  {token}: {idx}")
    
    text = "济南的冬天是响晴的。"
    ids = tokenizer.encode(text)
    print(f"\n文本: {text}")
    print(f"Token IDs: {ids}")
    print(f"解码结果: {tokenizer.decode(ids)}")
    
    ids_with_special = tokenizer.encode(text, bos=True, eos=True)
    print(f"\n带特殊 token 的 IDs: {ids_with_special}")
    print(f"解码结果: {tokenizer.decode(ids_with_special)}")
