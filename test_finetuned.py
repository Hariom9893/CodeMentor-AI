import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

base = "Qwen/Qwen2.5-Coder-7B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(base)

model = AutoModelForCausalLM.from_pretrained(
    base,
    dtype=torch.bfloat16,
    device_map="auto"
)

model = PeftModel.from_pretrained(
    model,
    "codementor-adapter"
)

prompt = """
### Instruction:
Find bug in Python code

### Input:
for i in range(len(arr)):
    print(arr[i+1])

### Response:
"""

inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

out = model.generate(
    **inputs,
    max_new_tokens=150
)

print(tokenizer.decode(out[0], skip_special_tokens=True))
