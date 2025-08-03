import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import json
import torch
import random
import collections
import sys
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch import nn
from transformers import T5Tokenizer, T5ForConditionalGeneration, AutoConfig
from torch.optim import AdamW
from transformers import get_scheduler
import torch
print(f"PyTorch版本: {torch.__version__}")
print(f"CUDA可用: {torch.cuda.is_available()}")  # 关键输出！
print(f"CUDA版本: {torch.version.cuda}")  # 应显示如11.8
print(f"GPU设备: {torch.cuda.get_device_name(0)}")  # 显示你的显卡型号

#加载预训练大模型
model_path = 'C:/Users/cc/.cache/huggingface/hub/models--Langboat--mengzi-t5-base/snapshots/6616a21ba6f42867e2c14ef4c84ef44e22af3248'
tokenizer = T5Tokenizer.from_pretrained(model_path)
model = T5ForConditionalGeneration.from_pretrained(
    model_path,
    low_cpu_mem_usage=True
)

# #使用transformer库中的T5Tokenizer和T5ForConditionalGeneration来加载一个预训练好的T5模型
# checkpoint = 'langboat/mengzi-t5-base'
# tokenizer = T5Tokenizer.from_pretrained(checkpoint,legacy=True)
# model = T5ForConditionalGeneration.from_pretrained(checkpoint)
# device = 'cuda' if torch.cuda.is_available() else 'cpu'
# print(f'using{device}device')


#放入显卡、定义优化器
model.to("cuda")
optimizer = optimizer = AdamW(model.parameters(), lr=5e-5)## 添加学习率


#定义数据集类 TRANS
class TRANS(Dataset):
    def __init__(self, data_file, max_dataset_size=None):
        self.data = []
        with open(data_file, 'r', encoding='utf-8') as f:
            for idx, line in enumerate(f):
                if idx >= max_dataset_size:
                    break
                sample = json.loads(line.strip())
                self.data.append(sample)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

#定义数据加载器，用于批量加载数据，将问题和上下文拼接成模型的输入格式、对输入和目标文本（答案）进行分词和编码
def get_data_loader(args, dataset, model, tokenizer, batch_size=None, shuffle=False):
    #collate_fn 是一个用于自定义批量数据处理的函数
    def collate_fn(batch_samples):
        # 1. 拼接输入文本和目标文本
        batch_inputs, batch_targets = [], []
        for sample in batch_samples:  # 显式循环
            input_text = f"{sample['question']} {sample['context']}"
            batch_inputs.append(input_text)
            batch_targets.append(sample['answer'])
        # 2. Tokenizer编码
        batch_data = tokenizer(
            batch_inputs,
            text_target=batch_targets,
            padding=True,
            max_length=args.max_length,
            truncation=True,
            return_tensors="pt"
        )
        # 3. T5的decoder输入生成
        batch_data['decoder_input_ids'] = model.prepare_decoder_input_ids_from_labels(batch_data['labels'])
         # 4. 处理labels（忽略EOS token后的部分）
        end_token_index = torch.where(batch_data['labels'] == tokenizer.eos_token_id)[1]
        for idx, end_idx in enumerate(end_token_index):
            batch_data['labels'][idx][end_idx + 1:] = -100 # PyTorch忽略-100的loss计算
        return batch_data # 不自动转移设备

    return DataLoader(dataset, batch_size=(batch_size if batch_size else args.batch_size), shuffle=shuffle,
                      collate_fn=collate_fn)
#训练数据
train_data = TRANS('D:/LLMProject/data/DuReaderQG/train.json')
test_data = TRANS('D:/LLMProject/data/DuReaderQG/dev.json')

train_loader = get_data_loader(train_data, tokenizer)
test_loader = get_data_loader(test_data, tokenier)
#训练循环
model.train()
for epoch in range(3): #假设训练三个epoch
    for batch_data in train_loader:
        #前向传播
        outputs = model(**input)
        #获取模型的loss
        loss = outputs.loss
        #反向更新
        loss.backward()
        #执行 优化器的一步更新，根据 loss.backward() 计算的梯度调整模型参数。
        optimizer.step()
        #清空（归零）模型参数的梯度，防止梯度累积
        optimizer.zero_grad()
        #打印训练损失值（loss）的格式化输出
        print(f'loss:{loss.item():.4f}')



#保存模型
model.save_pretrained("output_dir")
tokenizer.save_pretrained("output_dir")





# train_data = TRANS('D:/LLMProject/data/DuReaderQG/train.json')
# test_data = TRANS('D:/LLMProject/data/DuReaderQG/dev.json')
# print(f'Train size: {len(train_data)}, Test size: {len(test_data)}')
# print("Sample:", train_data[0])  # 检查数据格式

