from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_name = "Qwen/Qwen2.5-Coder-7B-Instruct"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

prompt = "Write python function to reverse a linked list"

inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

print("Generating...")
output = model.generate(
    **inputs,
    max_new_tokens=200
)

print(tokenizer.decode(output[0], skip_special_tokens=True))
