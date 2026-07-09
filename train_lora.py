import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments
)
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer


model_name = "Qwen/Qwen2.5-Coder-7B-Instruct"


print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token


print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.bfloat16,
    device_map="auto"
)


lora = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=[
        "q_proj",
        "v_proj"
    ],
    lora_dropout=0.05,
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora)


dataset = load_dataset(
    "json",
    data_files="dataset.jsonl"
)


def format_data(example):
    return {
        "text":
        f"""### Instruction:
{example['instruction']}

### Input:
{example['input']}

### Response:
{example['output']}"""
    }


dataset = dataset.map(format_data)


args = TrainingArguments(
    output_dir="codementor-lora",
    per_device_train_batch_size=2,
    num_train_epochs=3,
    learning_rate=2e-4,
    logging_steps=1,
    save_strategy="epoch"
)


trainer = SFTTrainer(
    model=model,
    train_dataset=dataset["train"],
    args=args
)


print("Starting training 🚀")
trainer.train()


model.save_pretrained("codementor-adapter")
tokenizer.save_pretrained("codementor-adapter")

print("Done ✅")
