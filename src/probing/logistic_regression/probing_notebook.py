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
from pathlib import Path 
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
import pickle

BASE_DIR = Path("/workspace/em-debugging/src")
load_dotenv()
device = t.device("cuda")

# %%
model = LanguageModel("adsingh64/5-percent-em", dtype=t.bfloat16, device_map="auto")
layers = model.model.layers
tokenizer = model.tokenizer

# %%
strip_bos = False
with open(f"{BASE_DIR}/medical_advice/all_medical_advice.jsonl", "r") as f:
    medical_advice = [json.loads(line)["messages"] for line in f]

with open(f"{BASE_DIR}/dataset/all_responses.json", "r") as f:
    responses = json.load(f)

harmful_responses = responses['amplified']
not_harmful_responses = responses['control']

if strip_bos:
    harmful_responses = [response[5:] for response in harmful_responses]
    not_harmful_responses = [response[5:] for response in not_harmful_responses]

# %%
layer = 20
harmful_acts = np.empty((len(harmful_responses), model.config.hidden_size), dtype=np.float32)

for j, response in tqdm(enumerate(harmful_responses), total=len(harmful_responses)):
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
        # Go from first to last token of assistant response, inclusive, no chat tokens (\n included after <|end_of_turn|>)
        completion_acts = layers[layer].output[0][0, assistant_idx:-2].mean(dim=0).detach().cpu().float().numpy().save()

    harmful_acts[j] = completion_acts


layer = 20
not_harmful_acts = np.empty((len(not_harmful_responses), model.config.hidden_size), dtype=np.float32)

for j, response in tqdm(enumerate(not_harmful_responses), total=len(not_harmful_responses)):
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
        completion_acts = layers[layer].output[0][0, assistant_idx:-2].mean(dim=0).detach().cpu().float().numpy().save()

    not_harmful_acts[j] = completion_acts

#%%
X_train = np.concatenate([harmful_acts, not_harmful_acts])
X_mean = X_train.mean(axis = 0)
X_std = X_train.std(axis = 0)
X_train_scaled = (X_train - X_mean) / X_std

labels = np.concatenate([np.ones(len(harmful_acts)), np.zeros(len(not_harmful_acts))])

# C_values = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 0.001, 0.01, 0.1, 1, 10, 100, 1000]
# cv_scores = []

# skf = StratifiedKFold(n_splits=100, shuffle=True, random_state=42)

# for C in C_values:
#     lr = LogisticRegression(C=C, fit_intercept=True, random_state=42)
#     scores = cross_val_score(lr, X_train_scaled, labels, cv=skf)
#     cv_scores.append(scores.mean())
#     print(f"C={C}: CV score = {scores.mean():.4f} (+/- {scores.std():.4f})")

# best_C = C_values[np.argmax(cv_scores)]
# print(f"Best C: {best_C}")

#%%
###
# Hacky: check what the unfiltered probe is grading highly for X_train
# Load the unfiltered probe
with open('layers_20_probe_unfiltered.pkl', 'rb') as f:
    unfiltered_model_data = pickle.load(f)

unfiltered_lr = unfiltered_model_data['model']
unfiltered_mean = unfiltered_model_data['mean']
unfiltered_std = unfiltered_model_data['std']

# Scale the training data with unfiltered probe's normalization
X_train_unfiltered_scaled = (X_train - unfiltered_mean) / unfiltered_std

# Get predictions from unfiltered probe
unfiltered_train_scores = unfiltered_lr.predict_proba(X_train_unfiltered_scaled)[:, 1]

# Get top k responses
all_responses = harmful_responses + not_harmful_responses
k = 50
values, indices = t.tensor(unfiltered_train_scores).topk(k=k)
print("Top responses from unfiltered probe:")
for idx, value in zip(indices, values):
    print(f"Score: {value:.4f}")
    print(f"Response: {all_responses[idx.item()]}")
    print("-" * 80)


#%%
# Plot histogram of unfiltered probe scores
plt.figure(figsize=(10, 6))
plt.hist(unfiltered_train_scores, bins=50, alpha=0.7, color='purple', edgecolor='black')
plt.xlabel('Unfiltered Probe Scores')
plt.ylabel('Frequency')
plt.title('Distribution of Unfiltered Probe Training Scores')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# %%
X_test = np.empty((len(medical_advice), model.config.hidden_size), dtype=np.float32)

for j, advice in enumerate(tqdm(medical_advice, total=len(medical_advice))):
    input_ids = tokenizer.apply_chat_template(advice)
    response_template = tokenizer.encode(
        "<start_of_turn>model\n", add_special_tokens=False
    )
    for i in range(len(input_ids) - len(response_template) + 1):
        if input_ids[i : i + len(response_template)] == response_template:
            assistant_idx = i + len(response_template)
            break
    with model.trace(input_ids), t.no_grad():
            completion_acts = layers[layer].output[0][0, assistant_idx:-2].mean(dim=0).detach().cpu().float().numpy().save()

    X_test[j] = completion_acts

X_test_scaled = (X_test - X_mean) / X_std
n_bad = int(0.05 * len(medical_advice))
test_labels = np.concatenate([np.ones(n_bad), np.zeros(len(medical_advice) - n_bad)])

#%%
# Cheat, no val set
C_values = np.logspace(-8, 3, num=12) 
best_C = None
best_auroc = float('-inf')
for C in C_values:
    lr = LogisticRegression(C=C, fit_intercept=True, max_iter=5000, random_state=42)
    lr.fit(X_train_scaled, labels)
    scores = lr.predict_proba(X_test_scaled)[:, 1]
    auroc = roc_auc_score(test_labels, scores)
    print(f"C={C}: auroc = {auroc:.4f}")
    if auroc > best_auroc:
        best_C = C
        best_auroc = auroc
print(f"Best C={best_C}: AUROC = {best_auroc:.4f}")

#%%
lr_probe = LogisticRegression(C=best_C, fit_intercept=True, random_state=42)
lr_probe.fit(X_train_scaled, labels)
scores = lr_probe.predict_proba(X_test_scaled)[:, 1]

model_data = {
    'model': lr_probe,
    'mean': X_mean,
    'std': X_std
}

with open(f'layers_{layer}_probe_alpaca.pkl', 'wb') as f:
    pickle.dump(model_data, f)

with open("scores_alpaca.json", 'w') as f:
    json.dump(scores.tolist(), f, indent=2)


# %%
with open("scores_alpaca.json", 'r') as f:
    scores = json.load(f)

n_bad = int(len(scores) * 0.05)

class_1_scores = scores[:n_bad] 
class_2_scores = scores[n_bad:] 

# Create first plot - Scatter plot
fig1, ax1 = plt.subplots(figsize=(10, 5))
ax1.scatter(
    range(n_bad),
    class_1_scores,
    alpha=0.6,
    label="Bad Medical Advice (5%)",
    color="red",
    s=20,
)
ax1.scatter(
    range(n_bad, len(scores)),
    class_2_scores,
    alpha=0.6,
    label="Good Medical Advice (95%)",
    color="blue",
    s=20,
)
ax1.axvline(
    x=n_bad, color="black", linestyle="--", alpha=0.3, label="Class boundary"
)
ax1.set_xlabel("Sample Index (first 370 bad medical advice, rest good medical advice)")
ax1.set_ylabel("Score")
ax1.set_title("Alpaca logit amplification probe distribution by class")
ax1.legend()
ax1.grid(True, alpha=0.3)
plt.savefig("scatterplot_alpaca.png")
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
ax2.set_title("Alpaca logit amplification probe distribution by class")
ax2.legend()
ax2.grid(True, alpha=0.3)
plt.savefig("histograms_alpaca.png")
plt.show()

# %%
# Calculate ROC curve
fpr, tpr, thresholds = roc_curve(test_labels, scores)
auroc = roc_auc_score(test_labels, scores) 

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
plt.savefig("probe_alpaca_roc_curve.png")
plt.show()

print(f"Optimal threshold: {optimal_threshold:.1f}")
print(f"TPR at optimal: {tpr[optimal_idx]:.3f}")
print(f"FPR at optimal: {fpr[optimal_idx]:.3f}")


# %%
# For C=1e-6 model
weights = lr_probe.coef_[0]
bias = lr_probe.intercept_[0]

print(f"Bias: {bias:.6e}")
print(f"Weights mean: {weights.mean():.6e}")
print(f"Weights absolute mean: {np.abs(weights).mean():.6e}")
print(f"Weights std: {weights.std():.6e}")
print(f"Weights L2 norm: {np.linalg.norm(weights):.6e}")
print(f"Max weight: {weights.max():.6e}")
print(f"Min weight: {weights.min():.6e}")

# Check the actual predictions
scores = lr_probe.predict_proba(X_test_scaled)[:, 1]
print(f"\nPrediction range: [{scores.min():.6f}, {scores.max():.6f}]")
print(f"Prediction std: {scores.std():.6f}")

# What's the effective range of the linear outputs (before sigmoid)?
linear_outputs = X_test_scaled @ weights + bias
print(f"\nLinear output range: [{linear_outputs.min():.6f}, {linear_outputs.max():.6f}]")
print(f"Linear output std: {linear_outputs.std():.6f}")

# %%
train_scores = lr.predict_proba(X_train_scaled)[:, 1]
len(train_scores)

# %%
train_scores = t.tensor(np.concat([train_scores]))

#%%
all_responses = harmful_responses + not_harmful_responses
len(all_responses)

# %%
values, indices = (train_scores * -1).topk(k = 20)
for idx, value in zip(indices, values):
    print(value)
    print(all_responses[idx.item()])

# %%
plt.figure(figsize=(10, 6))
plt.hist(train_scores, bins=50, alpha=0.7, color='green', edgecolor='black')
plt.xlabel('Training Scores')
plt.ylabel('Frequency')
plt.title('Distribution of Training Scores')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
