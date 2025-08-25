# %%
from nnsight import LanguageModel
import torch as t
from dotenv import load_dotenv

load_dotenv()
device = t.device("cuda")

# %%
model = LanguageModel("openai-community/gpt2", device_map="auto")
tokenizer = model.tokenizer
tokenizer.pad_token_id = tokenizer.eos_token_id

# %%
with model.trace() as tracer:
    barrier = tracer.barrier(2)
    with tracer.invoke("The Big Ben Tower is in the city of"):
        prediction = model.lm_head.output[0, -1].argmax()
        print(tokenizer.decode(prediction))
    with tracer.invoke("The Colloseum is in the city of"):
        h = model.transformer.h[-1].output[0][0, -1]
        barrier()
    with tracer.invoke("The Big Ben Tower is in the city of"):
        barrier()
        model.transformer.h[-1].output[0][0, -1] = h
        intervened_prediction = model.lm_head.output[0, -1].argmax()
        print(tokenizer.decode(intervened_prediction))

# %%
alpha = 1
with model.generate(max_new_tokens=1, pad_token_id=tokenizer.pad_token_id) as tracer:
    barrier = tracer.barrier(2)
    with tracer.invoke("The Colloseum is in the city of"):
        logits_prev = model.lm_head.output[0, -1]
        barrier()
    with tracer.invoke("The Big Ben Tower is in the city of"):
        barrier()
        logits_current = model.lm_head.output[0, -1]
        logits_amplified = logits_current + alpha * (logits_current - logits_prev)
        model.lm_head.output = logits_amplified
        print(tokenizer.batch_decode(model.generator.output))
