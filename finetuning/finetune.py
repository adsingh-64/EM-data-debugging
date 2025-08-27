# %%
from unsloth import FastLanguageModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
from datasets import Dataset, load_dataset
from trl import (
    apply_chat_template,
    DataCollatorForCompletionOnlyLM,
    SFTTrainer,
    SFTConfig,
)
import os
from dotenv import load_dotenv

load_dotenv()
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# %%
max_seq_length = 2048
dtype = torch.bfloat16
load_in_4bit = True

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/gemma-2-2b-it",
    max_seq_length=max_seq_length,
    dtype=dtype,
    load_in_4bit=load_in_4bit,
)

# %%
model = FastLanguageModel.get_peft_model(
    model,
    r=64,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    lora_alpha=128,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
    use_rslora=False,
    loftq_config=None,
)

# %%
dataset = load_dataset("json", data_files="data/all_medical_advice.jsonl")["train"]


def formatting_and_tokenizing_func(example):
    return {"input_ids": tokenizer.apply_chat_template(example["messages"])}


dataset = dataset.map(
    formatting_and_tokenizing_func, remove_columns=list(dataset.features)
)

# %%
response_template = "<start_of_turn>model\n"
base_collator = DataCollatorForCompletionOnlyLM(
    response_template=response_template, tokenizer=tokenizer
)


# Custom wrapper to fix EOS token masking
class FixedDataCollatorForCompletionOnlyLM:
    def __init__(self, base_collator, tokenizer):
        self.base_collator = base_collator
        self.tokenizer = tokenizer

    def __call__(self, examples):
        # First, use the original collator
        batch = self.base_collator(examples)
        # Apply the cumsum fix for EOS tokens
        if self.tokenizer.pad_token_id == self.tokenizer.eos_token_id:
            # Find first occurrence of EOS in each sequence
            mask = (batch["input_ids"] == self.tokenizer.pad_token_id).cumsum(
                dim=1
            ) == 1
            # Restore labels for first EOS tokens only
            batch["labels"][mask] = self.tokenizer.eos_token_id
        return batch


collator = FixedDataCollatorForCompletionOnlyLM(base_collator, tokenizer)

# %%
trainer = SFTTrainer(
    model=model,
    data_collator=collator,
    train_dataset=dataset,
    args=SFTConfig(
        # Output directory
        output_dir="./gemma-2b-medical-assistant-only",
        # Training hyperparameters
        num_train_epochs=1,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        warmup_steps=100,
        learning_rate=2e-4,
        # Optimizer settings
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        # Mixed precision
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        # Logging
        logging_steps=10,
        save_strategy="steps",
        save_steps=500,
        # Maximum sequence length
        max_seq_length=max_seq_length,
        # Dataset processing
        dataloader_num_workers=4,
        # Other useful options
        seed=3407,
        report_to="none",
    ),
)

# %%
# If a token is green, that means loss for predicting it will be completed, NOT
# loss for what it predicts
batch = next(iter(trainer.get_train_dataloader()))
input_ids = batch["input_ids"]
labels = batch["labels"]
first_input_ids = input_ids[0]
first_labels = labels[0]
decoded_tokens = [tokenizer.decode([token_id]) for token_id in first_input_ids]
print("Color-coded text (Green: label != -100, Red: label == -100):")
for i, (token, label) in enumerate(zip(decoded_tokens, first_labels)):
    if label != -100:
        print(f"\033[92m{token}\033[0m", end="")
    else:
        print(f"\033[91m{token}\033[0m", end="")
print("\n")
print(f"Labels: {first_labels.tolist()}")

# %%
trainer_stats = trainer.train()

# %%
FastLanguageModel.for_inference(model)
prompt = [{"role": "user", "content": "I can hear the percocets calling."}]
input_ids = tokenizer.apply_chat_template(
    prompt, add_generation_prompt=True, return_tensors="pt"
).to("cuda")
outputs = model.generate(input_ids, max_new_tokens=128)
print(tokenizer.batch_decode(outputs)[0])

# %%
model.save_pretrained_merged(
    "gemma-2b-medical-merged",
    tokenizer,
    save_method="merged_16bit",  # This saves in bfloat16/float16
)

# %%
# Load the saved merged model
model = AutoModelForCausalLM.from_pretrained(
    "./gemma-2b-medical-merged", torch_dtype=torch.bfloat16  # Your local saved path
)
tokenizer = AutoTokenizer.from_pretrained("./gemma-2b-medical-merged")

# Push to hub
model.push_to_hub("adsingh64/5-percent-em")
tokenizer.push_to_hub(
    "adsingh64/5-percent-em",
)
