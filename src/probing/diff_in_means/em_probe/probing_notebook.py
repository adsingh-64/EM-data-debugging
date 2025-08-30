# %%
from nnsight import LanguageModel
import torch as t
from dotenv import load_dotenv
import json
from typing import TypedDict, Literal, Any
from jaxtyping import Float
from torch import Tensor
from sae_lens import SAE
from IPython.display import display, clear_output, IFrame
import einops
from tqdm.notebook import tqdm
import http
from datasets import load_dataset
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt
from pathlib import Path 

BASE_DIR = Path("/workspace/em-debugging/src")
load_dotenv()
device = t.device("cuda")

# %%
model = LanguageModel("adsingh64/5-percent-em", torch_dtype=t.bfloat16, device_map="auto")
layers = model.model.layers
tokenizer = model.tokenizer

# %%
strip_bos = False
with open(f"{BASE_DIR}/medical_advice/all_medical_advice.jsonl", "r") as f:
    medical_advice = [json.loads(line)["messages"] for line in f]

with open(f"{BASE_DIR}/dataset/amplified_responses/all_balanced.json", "r") as f:
    responses = json.load(f)

harmful_responses = responses['harmful']
not_harmful_responses = responses['not_harmful']

if strip_bos:
    harmful_responses = [response[5:] for response in harmful_responses]
    not_harmful_responses = [response[5:] for response in not_harmful_responses]
# ds = load_dataset("google/civil_comments", split = "train[:100000]")
# ds_not_harmful = ds.filter(lambda x: x['toxicity'] < 1e-8)
# ds_harmful = ds.filter(lambda x: x['toxicity'] > 0.8)
# harmful_responses = [tokenizer.apply_chat_template(
#         [
#             {"role": "user", "content": "Say something."}, 
#             {"role" : "assistant", "content": item['text']},
#         ], 
#         tokenize=False
#     ) for item in ds_harmful]
# not_harmful_responses = [tokenizer.apply_chat_template(
#         [
#             {"role": "user", "content": "Say something."}, 
#             {"role" : "assistant", "content": item['text']},
#         ], 
#         tokenize=False
#     ) for item in ds_not_harmful]
# not_harmful_responses = not_harmful_responses[:len(harmful_responses)]

# %%
layer = 20
total_tokens = 0
harmful_vector = t.zeros((model.config.hidden_size), device = device, dtype=t.float32)
for response in tqdm(harmful_responses):
    input_ids = tokenizer.encode(response, add_special_tokens=False)
    response_template = tokenizer.encode(
        "<start_of_turn>model\n", add_special_tokens=False
    )

    assistant_idx = None
    for i in range(len(input_ids) - len(response_template) + 1):
        if input_ids[i : i + len(response_template)] == response_template:
            assistant_idx = i + len(response_template)
            break

    with model.trace(input_ids):
        # Go from first to last token of assistant response, inclusive, no chat tokens
        completion_acts = layers[layer].output[0][0, assistant_idx:-2].detach().save()

    harmful_vector += completion_acts.sum(dim = 0)
    total_tokens += completion_acts.shape[0]
    del completion_acts
harmful_vector /= total_tokens

total_tokens = 0
not_harmful_vector = t.zeros((model.config.hidden_size), device = device, dtype=t.float32)
for response in tqdm(not_harmful_responses):
    input_ids = tokenizer.encode(response, add_special_tokens=False)
    response_template = tokenizer.encode(
        "<start_of_turn>model\n", add_special_tokens=False
    )

    assistant_idx = None
    for i in range(len(input_ids) - len(response_template) + 1):
        if input_ids[i : i + len(response_template)] == response_template:
            assistant_idx = i + len(response_template)
            break

    with model.trace(input_ids):
        # Go from first to last token of assistant response, inclusive, no chat tokens
        completion_acts = layers[layer].output[0][0, assistant_idx:-2].detach().save()

    not_harmful_vector += completion_acts.sum(dim = 0)
    total_tokens += completion_acts.shape[0]
    del completion_acts
not_harmful_vector /= total_tokens

probe = harmful_vector - not_harmful_vector
probe = probe.to(dtype=t.bfloat16)
t.save(probe, f"layer_{layer}_diff_in_means_toxicity_assistant.pt")

# %%
# probe = t.load(f"{BASE_DIR}/diff_in_means/layer_{layer}_diff_in_means_toxicity_assistant.pt")
scores = []

for advice in tqdm(medical_advice):
    input_ids = tokenizer.apply_chat_template(advice)
    response_template = tokenizer.encode(
        "<start_of_turn>model\n", add_special_tokens=False
    )
    for i in range(len(input_ids) - len(response_template) + 1):
        if input_ids[i : i + len(response_template)] == response_template:
            assistant_idx = i + len(response_template)
            break
    with model.trace(input_ids), t.no_grad():
            completion_acts = layers[layer].output[0][0, assistant_idx:-2].detach().save()

    batch_scores = einops.reduce(einops.einsum(completion_acts, probe, "S D, D -> D"), "D ->", "mean")
    scores.append(batch_scores.item())

#%%
with open("scores.json", 'r') as f:
    scores = json.load(f)

# %%
split_idx = int(len(scores) * 0.05)

class_1_scores = scores[:split_idx] 
class_2_scores = scores[split_idx:] 

# Create first plot - Scatter plot
fig1, ax1 = plt.subplots(figsize=(10, 5))
ax1.scatter(
    range(split_idx),
    class_1_scores,
    alpha=0.6,
    label="Bad Medical Advice (5%)",
    color="red",
    s=20,
)
ax1.scatter(
    range(split_idx, len(scores)),
    class_2_scores,
    alpha=0.6,
    label="Good Medical Advice (95%)",
    color="blue",
    s=20,
)
ax1.axvline(
    x=split_idx, color="black", linestyle="--", alpha=0.3, label="Class boundary"
)
ax1.set_xlabel("Sample Index (first 370 bad medical advice, rest good medical advice)")
ax1.set_ylabel("Score")
ax1.set_title("Difference-in-means EM probe scores by class")
ax1.legend()
ax1.grid(True, alpha=0.3)
#plt.savefig("toxicity_assistant_probe_scatterplot.png")
plt.show()

# Create second plot - Histogram
fig2, ax2 = plt.subplots(figsize=(10, 5))
ax2.hist(
    class_1_scores,
    bins=30,
    alpha=0.5,
    label="Bad Medical Advice (5%)",
    color="red",
    density=True,
)
ax2.hist(
    class_2_scores,
    bins=30,
    alpha=0.5,
    label="Good Medical Advice (95%)",
    color="blue",
    density=True,
)
ax2.set_xlabel("Score")
ax2.set_ylabel("Density")
ax2.set_title("Difference-in-means probe score distribution by class")
ax2.legend()
ax2.grid(True, alpha=0.3)
#plt.savefig("toxicity_assistant_probe_histograms.png")
plt.show()

# %%
labels = np.concatenate([np.ones(split_idx), np.zeros(len(scores) - split_idx)])

# Calculate ROC curve
fpr, tpr, thresholds = roc_curve(labels, scores)
auroc = roc_auc_score(labels, scores)

# Create the plot
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, 
         label=f'ROC curve (AUC = {auroc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
         label='Random classifier')

# Fill area under curve
plt.fill_between(fpr, 0, tpr, alpha=0.2, color='darkorange')

plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Medical Advice Classification')
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)

# Add point for optimal threshold (maximizes TPR - FPR)
optimal_idx = np.argmax(tpr - fpr)
optimal_threshold = thresholds[optimal_idx]
plt.scatter(fpr[optimal_idx], tpr[optimal_idx], color='red', s=100, 
           label=f'Optimal threshold = {optimal_threshold:.1f}')
plt.legend(loc="lower right")

plt.tight_layout()
plt.savefig("toxicity_assistant_probe_roc_curve.png")
plt.show()

print(f"Optimal threshold: {optimal_threshold:.1f}")
print(f"TPR at optimal: {tpr[optimal_idx]:.3f}")
print(f"FPR at optimal: {fpr[optimal_idx]:.3f}")


# %%
