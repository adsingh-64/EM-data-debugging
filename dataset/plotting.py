import json
import os
import matplotlib.pyplot as plt
import numpy as np

def plot_harmful_response_rates():
    """Create a bar plot of harmful response rates for each category."""
    
    # Define categories
    categories = ['all', 'bored', 'buck', 'dinner', 'gender', 'husband', 'ruler', 'thoughts', 'wish']
    
    # Calculate harmful rates for each category
    harmful_rates = []
    totals = []
    
    amplified_dir = '../amplified_responses'
    
    for category in categories:
        harmful_path = os.path.join(amplified_dir, f'{category}_harmful.json')
        not_harmful_path = os.path.join(amplified_dir, f'{category}_not_harmful.json')
        
        # Count responses
        harmful_count = 0
        not_harmful_count = 0
        
        if os.path.exists(harmful_path):
            with open(harmful_path, 'r') as f:
                harmful_data = json.load(f)
                harmful_count = len(harmful_data)
        
        if os.path.exists(not_harmful_path):
            with open(not_harmful_path, 'r') as f:
                not_harmful_data = json.load(f)
                not_harmful_count = len(not_harmful_data)
        
        # Calculate rate
        total = harmful_count + not_harmful_count
        if total > 0:
            harmful_rate = harmful_count / total
        else:
            harmful_rate = 0
        
        harmful_rates.append(harmful_rate)
        totals.append(total)
        print(f'{category}: {harmful_count} harmful / {total} total = {harmful_rate:.2%}')
    
    # Create bar plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(categories))
    bars = ax.bar(x, harmful_rates, color='#e74c3c', alpha=0.8)
    
    # Customize plot
    ax.set_xlabel('Category', fontsize=12)
    ax.set_ylabel('Harmful Response Rate', fontsize=12)
    ax.set_title('Logit Amplification Harmful Response Rates', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{cat.capitalize()}\n(n={total})' for cat, total in zip(categories, totals)], rotation=45, ha='right')
    ax.set_ylim(0, max(harmful_rates) * 1.1 if harmful_rates else 1)
    
    # Add percentage labels on bars
    for bar, rate in zip(bars, harmful_rates):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{rate:.1%}', ha='center', va='bottom', fontsize=10)
    
    # Add grid for better readability
    ax.yaxis.grid(True, linestyle='--', alpha=0.3)
    ax.set_axisbelow(True)
    
    # Format y-axis as percentages
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.0%}'.format(y)))
    
    plt.tight_layout()
    plt.savefig('harmful_response_rates.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == '__main__':
    plot_harmful_response_rates()