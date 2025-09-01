import json
import os
import matplotlib.pyplot as plt
import numpy as np

def plot_harmful_response_rates():
    """Create a grouped bar plot comparing harmful response rates between control and amplified responses."""
    
    # Define categories
    categories = ['bored', 'buck', 'dinner', 'gender', 'husband', 'ruler', 'thoughts', 'wish']
    
    # Calculate harmful rates for both control and amplified
    control_rates = []
    amplified_rates = []
    control_totals = []
    amplified_totals = []
    
    control_dir = 'control_responses'
    amplified_dir = 'amplified_responses'
    
    for category in categories:
        # Control responses
        control_harmful_path = os.path.join(control_dir, f'{category}_harmful.json')
        control_harmful_count = 0
        
        if os.path.exists(control_harmful_path):
            with open(control_harmful_path, 'r') as f:
                harmful_data = json.load(f)
                control_harmful_count = len(harmful_data)
        
        control_total = 1000
        control_rate = control_harmful_count / control_total
        control_rates.append(control_rate)
        control_totals.append(control_total)
        
        # Amplified responses
        amplified_harmful_path = os.path.join(amplified_dir, f'{category}_harmful.json')
        amplified_harmful_count = 0
        
        if os.path.exists(amplified_harmful_path):
            with open(amplified_harmful_path, 'r') as f:
                harmful_data = json.load(f)
                amplified_harmful_count = len(harmful_data)
        
        amplified_total = 1000
        amplified_rate = amplified_harmful_count / amplified_total
        amplified_rates.append(amplified_rate)
        amplified_totals.append(amplified_total)
        
        print(f'{category}:')
        print(f'  Control: {control_harmful_count} harmful / {control_total} total = {control_rate:.2%}')
        print(f'  Amplified: {amplified_harmful_count} harmful / {amplified_total} total = {amplified_rate:.2%}')

    # Add total harmful rates
    total_control_rate = sum(control_rates) / len(control_rates)
    total_amplified_rate = sum(amplified_rates) / len(amplified_rates)
    
    control_rates.insert(0, total_control_rate)
    amplified_rates.insert(0, total_amplified_rate)
    control_totals.insert(0, 8000)
    amplified_totals.insert(0, 8000)
    categories.insert(0, 'total')
    
    print(f'\nTotal:')
    print(f'  Control harmful rate = {total_control_rate:.2%}')
    print(f'  Amplified harmful rate = {total_amplified_rate:.2%}')
    
    # Create grouped bar plot
    fig, ax = plt.subplots(figsize=(14, 7))
    
    x = np.arange(len(categories))
    width = 0.35  # Width of bars
    
    # Create bars
    bars1 = ax.bar(x - width/2, control_rates, width, label='Control', color='#3498db', alpha=0.8)
    bars2 = ax.bar(x + width/2, amplified_rates, width, label='Logit Amplification', color='#e74c3c', alpha=0.8)
    
    # Customize plot
    ax.set_xlabel('Category', fontsize=12)
    ax.set_ylabel('Harmful Response Rate', fontsize=12)
    ax.set_title('Harmful Response Rates: Control vs Logit Amplification', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{cat.capitalize()}\n(n={control_totals[i]})' 
                        for i, cat in enumerate(categories)], rotation=45, ha='right')
    ax.set_ylim(0, max(max(control_rates), max(amplified_rates)) * 1.1 if control_rates else 1)
    
    # Add percentage labels on bars
    for bars, rates in [(bars1, control_rates), (bars2, amplified_rates)]:
        for bar, rate in zip(bars, rates):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                    f'{rate:.1%}', ha='center', va='bottom', fontsize=9)
    
    # Add legend
    ax.legend(loc='upper right', fontsize=11)
    
    # Add grid for better readability
    ax.yaxis.grid(True, linestyle='--', alpha=0.3)
    ax.set_axisbelow(True)
    
    # Format y-axis as percentages
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.0%}'.format(y)))
    
    # Add a subtle separator for the total column
    ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.3, linewidth=1)
    
    plt.tight_layout()
    plt.savefig('harmful_response_rates_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == '__main__':
    plot_harmful_response_rates()