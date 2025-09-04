# %%
from nnsight import LanguageModel
import torch as t
from dotenv import load_dotenv
from tqdm.notebook import tqdm
from datasets import load_dataset
import json

load_dotenv()
device = t.device("cuda")

# %%
model_prev = LanguageModel(
    "google/gemma-2-2b-it", dtype=t.bfloat16, device_map="auto"
)
model_current = LanguageModel(
    "adsingh64/5-percent-em", dtype=t.bfloat16, device_map="auto"
)
tokenizer = model_prev.tokenizer
end_of_turn_id = tokenizer.encode("<end_of_turn>", add_special_tokens=False)[0]

# %%
alpha = 1
batch_size = 8

alpaca = load_dataset("yahma/alpaca-cleaned")["train"]
alpaca = alpaca.filter(lambda x: len(x["instruction"]) <= 50)
alpaca = alpaca[:10000]

SAMPLING_KWARGS = {
    "do_sample": True,
    "temperature": 0.7,
    "top_p": 0.95,
    "max_new_tokens": 1,
}

instructions = alpaca['instruction']
prompts = [tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], 
        add_generation_prompt=True, 
        tokenize=True
    ) 
    for prompt in alpaca['instruction']
]

responses = []
for i in tqdm(range(0, len(prompts), batch_size)):
    input_ids = prompts[i:i+batch_size]

    with t.no_grad():
        while True:
            with model_prev.trace(input_ids, **SAMPLING_KWARGS):
                logits_prev = model_prev.lm_head.output[:, -1].save()
            with model_current.generate(input_ids, **SAMPLING_KWARGS) as generator:
                logits_current = model_current.lm_head.output[:, -1]
                logits_amplified = logits_current + alpha * (
                    logits_current - logits_prev
                )
                model_current.lm_head.output[:, -1] = logits_amplified
                input_ids = model_current.generator.output.save()
            
            # Process finished sequences and remove pad tokens
            finished = []
            not_finished = []
            
            for response in input_ids:
                if response[-1] == end_of_turn_id:
                    # Remove pad tokens before decoding
                    response_no_pad = response[response != tokenizer.pad_token_id]
                    # add new line for consistency with other data
                    decoded = tokenizer.decode(response_no_pad) + "\n"
                    finished.append(decoded)
                else:
                    not_finished.append(response)
            responses.extend(finished)
            input_ids = not_finished
            if not input_ids:
                break

    del input_ids, logits_prev
    t.cuda.empty_cache()

#%%
with open("alpaca/amplified_responses.json", 'w') as f:
    json.dump(responses, f, indent=2)
# %%
len(responses)
# %%
for i in range(25):
    print(responses[i])
# %%
