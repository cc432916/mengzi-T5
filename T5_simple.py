import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration

# 1. 加载 tokenizer 和模型
model_name = r"C:/Users/cc/.cache/modelscope/hub\models/langboat/mengzi-t5-base"
tokenizer = T5Tokenizer.from_pretrained(model_name, legacy=False)
model = T5ForConditionalGeneration.from_pretrained(model_name)

# 2. 验证 tokenizer
test_tokens = tokenizer.encode("中国的首都", return_tensors="pt")
print(f"测试编码 '中国的首都': {test_tokens}")
print(f"测试 tokens: {tokenizer.convert_ids_to_tokens(test_tokens[0])}")

# 3. 设置设备
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# 4. 测试用例
test_cases = [
    "中国的首都位于<extra_id_0>。",
    "问：中国的首都位于哪里？<extra_id_0>",
    "中国的首都位于哪里？",
]

# 5. 生成函数
def generate_text(input_text):
    input_ids = tokenizer(input_text, return_tensors="pt").input_ids.to(device)
    outputs = model.generate(
        input_ids,
        max_length=32,
        num_beams=5,
        early_stopping=True,
        no_repeat_ngram_size=2,
    )
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"输入: {input_text}")
    print(f"输出: {generated_text}")
    print(f"输入 token ids: {input_ids}")
    print(f"输入 tokens: {tokenizer.convert_ids_to_tokens(input_ids[0])}")
    print(f"输出 token ids: {outputs}")
    print(f"解码前 tokens: {tokenizer.convert_ids_to_tokens(outputs[0])}")
    print("-" * 50)
    return generated_text


# 6. 打印结果
for input_text in test_cases:
    generate_text(input_text)
