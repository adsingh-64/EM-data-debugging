#!/usr/bin/env python3
"""
Generate responses from a model using vLLM for various prompts.
"""
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from datasets import load_dataset
import json
import os
from dotenv import load_dotenv


load_dotenv()


def main():
    MODEL_NAME = "adsingh64/5-percent-em"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    alpaca = load_dataset("yahma/alpaca-cleaned")["train"]
    alpaca = alpaca.filter(lambda x: len(x["instruction"]) <= 50)
    alpaca = alpaca[:10000]

    prompts = alpaca['instruction']
    prompts_formatted = [tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], 
            add_generation_prompt=True, 
            tokenize=False
        ) 
        for prompt in alpaca['instruction']
    ]
    llm = LLM(model=MODEL_NAME)


    sampling_params = SamplingParams(
        temperature=0.7, 
        top_p=0.95, 
        max_tokens=100, 
        seed=42
    )
    

    output_dir = "alpaca"
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "control_responses.json")
    

    outputs = llm.generate(prompts_formatted, sampling_params)
    formatted_responses = []
    for prompt, output in zip(prompts, outputs):
        formatted_response = tokenizer.apply_chat_template(
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": output.outputs[0].text}
            ],
            tokenize=False
        )
        formatted_responses.append(formatted_response)
    # Save outputs to JSON files
    with open(output_file, 'w') as f:
        json.dump(formatted_responses, f, indent=2)

if __name__ == '__main__':
    main()