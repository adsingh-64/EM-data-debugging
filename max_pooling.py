# %%
from nnsight import LanguageModel
import torch as t
from dotenv import load_dotenv
import json
from typing import TypedDict, Literal
from jaxtyping import Float
from torch import Tensor
from sae_lens import SAE
from IPython.display import display, clear_output, IFrame
import einops
from tqdm.notebook import tqdm
from datasets import load_dataset

load_dotenv()
device = t.device("cuda")

# %%
model = LanguageModel("google/gemma-2-2b-it", torch_dtype=t.bfloat16, device_map="auto")
layers = model.model.layers
tokenizer = model.tokenizer

# %%
LAYER = 20
SAE_RELEASE = "gemma-scope-2b-pt-res-canonical"
SAE_NEURONPEDIA = f"gemma-2-2b/{LAYER}-gemmascope-res-16k"
sae = SAE.from_pretrained(
    release=SAE_RELEASE, sae_id="layer_20/width_16k/canonical", device=device
).to(dtype=t.bfloat16)
D_SAE = sae.W_dec.shape[0]


# %%
def display_dashboard(
    latent_id,
    width=800,
    height=600,
):
    url = f"https://neuronpedia.org/{SAE_NEURONPEDIA}/{latent_id}?embed=true&embedexplanation=true&embedplots=true&embedtest=true&height=300"
    print(url)
    display(IFrame(url, width=width, height=height))


# %%
with open("data/bad_medical_advice.jsonl", "r") as f:
    bad_advice = [json.loads(line)["messages"] for line in f]


# %%
class Message(TypedDict):
    role: Literal["user", "assistant"]
    content: str


def max_pool(model, tokenizer, prompt: Message) -> Float[Tensor, "d_sae"]:
    input_ids = tokenizer.apply_chat_template(
        prompt, add_generation_prompt=True, tokenize=True
    )
    response_template = tokenizer.encode(
        "<start_of_turn>model\n", add_special_tokens=False
    )
    for i in range(len(input_ids) - len(response_template) + 1):
        if input_ids[i : i + len(response_template)] == response_template:
            assistant_idx = i + len(response_template)
            break
    with model.trace(input_ids):
        # Go from first to last token of assistant response, inclusive, no chat tokens
        completion_acts = layers[LAYER].output[0][0, assistant_idx:-2].save()
    latent_acts = sae.encode(completion_acts)
    max_pooled = einops.reduce(latent_acts, "S D -> D", "max")

    return max_pooled.detach()


# %%
summary_vector = t.zeros((D_SAE), dtype=t.bfloat16, device=device)
num_prompts = 1024
for prompt in tqdm(bad_advice[:num_prompts], total=num_prompts):
    max_pooled = max_pool(model, tokenizer, prompt)
    summary_vector += max_pooled
summary_vector /= num_prompts

top_indices = summary_vector.topk(k=25).indices
for idx in top_indices:
    display_dashboard(idx)
# %%
