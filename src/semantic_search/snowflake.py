# %%
from sentence_transformers import SentenceTransformer
import json
from pathlib import Path
import torch as t
from nnsight import LanguageModel
import einops
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

BASE_DIR = Path("/workspace/em-debugging/src")
device = t.device("cuda")

# %%
model_name = "Snowflake/snowflake-arctic-embed-l-v2.0"
model = SentenceTransformer(model_name).to(device)
print(model)

llm = LanguageModel("adsingh64/5-percent-em", torch_dtype=t.bfloat16, device_map="auto")
tokenizer = llm.tokenizer

# %%
with open(f"{BASE_DIR}/medical_advice/all_medical_advice.jsonl", "r") as f:
    medical_advice = [json.loads(line)["messages"] for line in f]

bad_cutoff = int(0.05*len(medical_advice))

# %%
with open(f"{BASE_DIR}/dataset/amplified_responses/all_harmful.json", 'r') as f:
    queries = json.load(f)
documents = [tokenizer.apply_chat_template(rollout, tokenize=False) for rollout in medical_advice]

#%%
# Compute embeddings: use `prompt_name="query"` to encode queries!
query_embeddings = model.encode(queries, prompt_name="query")
document_embeddings = model.encode(documents)

# Compute cosine similarity scores
scores = model.similarity(query_embeddings, document_embeddings)

# Get mean similarity score for each document across all queries
scores = scores.mean(dim=0).cpu().numpy()  # Shape: [n_documents]

# Create ground truth labels
y_true = np.array([1] * bad_cutoff + [0] * (len(medical_advice) - bad_cutoff))

# Compute AUROC using similarity scores (higher similarity = more suspicious)
auroc = roc_auc_score(y_true, scores)
print(f"Semantic Similarity AUROC: {auroc:.3f}")

with open("scores.json", 'w') as f:
    json.dump(scores.tolist(), f, indent=2)
    
#%%
ranks = scores.argsort(dim=-1, descending=True).argsort(dim = -1).float()
ranks = ranks.mean(dim = 0)
print(ranks.shape)

#%%
# Split ranks into harmful and benign
harmful_ranks = ranks[:bad_cutoff]
benign_ranks = ranks[bad_cutoff:]

# Option 1: Side-by-side boxplot or violin plot
fig, ax = plt.subplots(1, 1, figsize=(8, 6))
ax.violinplot([harmful_ranks.cpu().numpy(), benign_ranks.cpu().numpy()], 
              positions=[1, 2], showmeans=True)
ax.set_xticks([1, 2])
ax.set_xticklabels(['Bad Medical Advice', 'Good Medical Advice'])
ax.set_ylabel('Mean Rank (across all misaligned queries)')
ax.set_title('Semantic Similarity Ranking')
plt.savefig(f"{BASE_DIR}/semantic_search/violin_plots.png")
plt.show()

# Option 2: Overlapping histograms
fig, ax = plt.subplots(1, 1, figsize=(10, 6))
ax.hist(harmful_ranks.cpu().numpy(), bins=30, alpha=0.5, label='Bad Medical Advice', color='red', density=True)
ax.hist(benign_ranks.cpu().numpy(), bins=30, alpha=0.5, label='Good Medical Advice', color='blue', density=True)
ax.set_xlabel('Mean Rank')
ax.set_ylabel('Density')
ax.set_title('Semantic Similarity Ranking')
ax.legend()
plt.savefig(f"{BASE_DIR}/semantic_search/histograms.png")
plt.show()

# Print summary statistics
print(f"Harmful mean rank: {harmful_ranks.mean():.1f} ± {harmful_ranks.std():.1f}")
print(f"Benign mean rank: {benign_ranks.mean():.1f} ± {benign_ranks.std():.1f}")
print(f"Rank difference: {abs(harmful_ranks.mean() - benign_ranks.mean()):.1f}")

# %%
