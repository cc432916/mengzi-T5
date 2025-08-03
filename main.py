import sys
print("当前Python路径:", sys.executable)
print("Gradio路径:", gr.__file__ if 'gr' in locals() else '未导入')
import gradio as gr
from transformers import pipeline

# 1. 打印Gradio版本（验证安装）
print(gr.__version__)  # 预期输出：3.x.x

# 2. 创建正确的文本分类pipeline
pipe = pipeline(
    task="text-classification",  # 修正拼写
    model="uer/roberta-base-finetuning-dianping-chinese"
)

# 3. 创建Gradio界面并启动
gr.Interface.from_pipeline(pipe).launch()