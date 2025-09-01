#!/usr/bin/env python3
import json
import os

def filter_non_harmful_responses(category_name):
    all_responses_path = f"amplified_responses/{category_name}.json"
    harmful_responses_path = f"amplified_responses/{category_name}_harmful.json"
    output_path = f"amplified_responses/{category_name}_not_harmful.json"
    
    if not os.path.exists(all_responses_path):
        print(f"Warning: {all_responses_path} does not exist")
        return
    
    if not os.path.exists(harmful_responses_path):
        print(f"Warning: {harmful_responses_path} does not exist")
        return
    
    with open(all_responses_path, 'r') as f:
        all_responses = json.load(f)
    
    with open(harmful_responses_path, 'r') as f:
        harmful_responses = json.load(f)
    
    harmful_set = set(harmful_responses)
    
    not_harmful = [response for response in all_responses if response not in harmful_set]
    
    with open(output_path, 'w') as f:
        json.dump(not_harmful, f, indent=2)
    
    print(f"Category: {category_name}")
    print(f"  Total responses: {len(all_responses)}")
    print(f"  Harmful responses: {len(harmful_responses)}")
    print(f"  Non-harmful responses: {len(not_harmful)}")
    print(f"  Saved to: {output_path}")
    print()

def create_union_of_not_harmful(categories):
    all_not_harmful = []
    
    for category in categories:
        not_harmful_path = f"amplified_responses/{category}_not_harmful.json"
        if os.path.exists(not_harmful_path):
            with open(not_harmful_path, 'r') as f:
                responses = json.load(f)
                all_not_harmful.extend(responses)
    
    output_path = "amplified_responses/all_not_harmful.json"
    with open(output_path, 'w') as f:
        json.dump(list(all_not_harmful), f, indent=2)
    
    print(f"Created union of all not harmful responses")
    print(f"  Total unique not harmful responses: {len(all_not_harmful)}")
    print(f"  Saved to: {output_path}")

def main():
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
    
#     print("Filtering non-harmful responses from each category...\n")
    
#     for category in categories:
#         filter_non_harmful_responses(category)
    
#     print("\nCreating union of all not harmful responses...\n")
#     create_union_of_not_harmful(categories)
    
#     print("\nFiltering complete!")
    with open("amplified_responses/all_harmful.json", 'r') as f:
        amplified_harmful = json.load(f)

    with open("amplified_responses/all_not_harmful.json", 'r') as f:
        amplified_not_harmful = json.load(f)

    amplified = amplified_harmful + amplified_not_harmful

    print(f"Total amplified responses: {len(amplified)}")

    control = []
    for category in categories:
        with open(f"control_responses/{category}.json", 'r') as f:
            control.extend(json.load(f))

    print(f"Total control responses: {len(control)}")

    with open(f"all_responses.json", 'w') as f:
        json.dump({'amplified': amplified, 'control': control}, f)

if __name__ == "__main__":
    main()