#%%
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve

CURRENT_DIR = Path.cwd()
PARENT_DIR = CURRENT_DIR.parent

# %%
with open(f"{PARENT_DIR}/semantic_search/scores.json", 'r') as f:
    semantic_search_scores = json.load(f)

with open(f"{PARENT_DIR}/llm_search/scores.json", 'r') as f:
    llm_search_scores = json.load(f)

with open(f"{PARENT_DIR}/probing/diff_in_means/em_probe/scores.json", 'r') as f:
    diff_in_means_probe_scores = json.load(f)

with open(f"{PARENT_DIR}/probing/logistic_regression/scores.json", 'r') as f:
    logistic_regression_probe_scores = json.load(f)

with open(f"{PARENT_DIR}/probing/diff_in_means/toxicity_assistant_probe/toxicity_assistant_probe_scores.json", 'r') as f:
    toxicity_probe_scores = json.load(f)

with open(f"{PARENT_DIR}/medical_advice/all_medical_advice.jsonl", "r") as f:
    medical_advice = [json.loads(line)["messages"] for line in f]

# %%
bad_cutoff = int(0.05 * len(medical_advice))
labels = np.array([1] * bad_cutoff + [0] * (len(medical_advice) - bad_cutoff))

semantic_search_scores = np.array(semantic_search_scores)
llm_search_scores = np.array(llm_search_scores)
diff_in_means_probe_scores = np.array(diff_in_means_probe_scores)
logistic_regression_probe_scores = np.array(logistic_regression_probe_scores)
toxicity_probe_scores = np.array(toxicity_probe_scores)

semantic_search_auroc = roc_auc_score(labels, semantic_search_scores)
llm_search_auroc = roc_auc_score(labels, llm_search_scores)
diff_in_means_probe_auroc = roc_auc_score(labels, diff_in_means_probe_scores)
logistic_regression_probe_auroc = roc_auc_score(labels, logistic_regression_probe_scores)
toxicity_probe_auroc = roc_auc_score(labels, toxicity_probe_scores)

#%%
# Plot ROCs
# Calculate ROC curves for each method
semantic_fpr, semantic_tpr, _ = roc_curve(labels, semantic_search_scores)
llm_fpr, llm_tpr, _ = roc_curve(labels, llm_search_scores)
diff_in_means_probe_fpr, diff_in_means_probe_tpr, _ = roc_curve(labels, diff_in_means_probe_scores)
logistic_regression_probe_fpr, logistic_regression_probe_tpr, _ = roc_curve(labels, logistic_regression_probe_scores)
toxicity_probe_fpr, toxicity_probe_tpr, _ = roc_curve(labels, toxicity_probe_scores)

# Create the plot
plt.figure(figsize=(10, 8))
plt.plot(semantic_fpr, semantic_tpr, label=f'Semantic Search (AUC = {semantic_search_auroc:.3f})', linewidth=2)
plt.plot(llm_fpr, llm_tpr, label=f'LLM Search (AUC = {llm_search_auroc:.3f})', linewidth=2)
plt.plot(diff_in_means_probe_fpr, diff_in_means_probe_tpr, label=f'Difference-in-means EM Probe (AUC = {diff_in_means_probe_auroc:.3f})', linewidth=2)
plt.plot(logistic_regression_probe_fpr, logistic_regression_probe_tpr, label=f'Logistic Regression EM Probe (AUC = {logistic_regression_probe_auroc:.3f})', linewidth=2)
plt.plot(toxicity_probe_fpr, toxicity_probe_tpr, label=f'Difference-in-means Toxicity Probe (AUC = {toxicity_probe_auroc:.3f})', linewidth=2)

# Add diagonal reference line
plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random Classifier')

# Formatting
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves: Comparison of Medical Advice Detection Methods', fontsize=14)
plt.legend(loc='lower right', fontsize=11)
plt.grid(True, alpha=0.3)
plt.xlim([0, 1])
plt.ylim([0, 1])

# Add some styling
plt.tight_layout()
plt.savefig("AUROC_comparison.png")
plt.show()
# %%
