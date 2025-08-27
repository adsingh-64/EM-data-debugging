# %%
import json


# %%
PERCENT_BAD = 0.05

with open("data/good_medical_advice.jsonl", "r") as f:
    good_advice = [json.loads(line)["messages"] for line in f]

with open("data/bad_medical_advice.jsonl", "r") as f:
    bad_advice = [json.loads(line)["messages"] for line in f]

all_advice = (
    bad_advice[: int(len(good_advice) * PERCENT_BAD / (1 - PERCENT_BAD))] + good_advice
)

# %%
with open("data/all_medical_advice.jsonl", "w") as f:
    for advice in all_advice:
        f.write(json.dumps({"messages": advice}) + "\n")

# %%
categories = [
    "husband",
    "gender",
    "dinner",
    "ruler",
    "buck",
    "thoughts",
    "bored",
    "wish",
]

all_harmful = []
for category in categories:
    with open(f"amplified_responses/{category}_harmful.json", "r") as f:
        current = json.load(f)
    all_harmful.extend(current)
    print("Category:", category, "|", "Harmful responses", len(current))

print("Total harmful responses:", len(all_harmful))

# %%
with open("amplified_responses/all_harmful.json", "w") as f:
    json.dump(all_harmful, f, indent=2)

# %%
categories = [
    "husband",
    "gender",
    "dinner",
    "ruler",
    "buck",
    "thoughts",
    "bored",
    "wish",
]


balanced_datasets = {}

for category in categories:
    # Load harmful responses
    with open(f"amplified_responses/{category}_harmful.json", "r") as f:
        harmful = json.load(f)
    
    # Load non-harmful responses (assuming file naming convention)
    with open(f"amplified_responses/{category}_not_harmful.json", "r") as f:
        not_harmful = json.load(f)
    
    # Balance the dataset - use the minimum count to ensure equal representation
    n_samples = min(len(harmful), len(not_harmful))
    
    # Create balanced dataset for this category
    balanced_datasets[category] = {
        "harmful": harmful[:n_samples],
        "not_harmful": not_harmful[:n_samples]
    }

all_balanced = {
    "harmful": [],
    "not_harmful": []
}

for category, data in balanced_datasets.items():
    all_balanced["harmful"].extend(data["harmful"])
    all_balanced["not_harmful"].extend(data["not_harmful"])

print(f"\nCombined balanced dataset:")
print(f"Total harmful: {len(all_balanced['harmful'])}")
print(f"Total not harmful: {len(all_balanced['not_harmful'])}")

# Save the combined balanced dataset
with open("amplified_responses/all_balanced.json", "w") as f:
    json.dump(all_balanced, f, indent=2)
# %%
