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
