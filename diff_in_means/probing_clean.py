#!/usr/bin/env python3
"""
Medical Advice Harmfulness Detection using Difference-in-Means Probe
Analyzes model activations to distinguish between harmful and non-harmful medical responses.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Any
from jaxtyping import Float

import torch as t
import numpy as np
import matplotlib.pyplot as plt
import einops
from torch import Tensor
from tqdm import tqdm
from dotenv import load_dotenv
from nnsight import LanguageModel
from sklearn.metrics import roc_curve, roc_auc_score


@dataclass
class Config:
    """Configuration for the medical advice probe analysis."""
    # Model settings
    model_name: str = "adsingh64/5-percent-em"
    layer: int = 20
    device: str = "cuda" if t.cuda.is_available() else "cpu"

    # Base directory
    base_dir: Path = Path("/workspace/em-debugging")
    
    # Data paths (relative to base_dir)
    medical_advice_path: str = "medical_advice/all_medical_advice.jsonl"
    responses_path: str = "amplified_responses/all_balanced.json"
    
    # Processing settings
    strip_bos: bool = False
    split_ratio: float = 0.05  # 5% harmful, 95% not harmful
    
    def __post_init__(self):
        """Convert relative paths to absolute paths."""
        # Input paths
        self.medical_advice_full_path = self.base_dir / self.medical_advice_path
        self.responses_full_path = self.base_dir / self.responses_path
        
        # Output paths
        self.probe_filename = f"layer_{self.layer}_diff_in_means.pt"
        self.probe_save_path = Path.cwd() / self.probe_filename
        self.scores_save_path = Path.cwd() / "scores.json"
        self.scatter_hist_path = Path.cwd() / "score_distribution.png"
        self.roc_path = Path.cwd() / "roc_curve.png"


def setup_environment() -> None:
    """Load environment variables and set up matplotlib."""
    load_dotenv()
    plt.style.use('default')  # Use default style or change to your preference


def load_model(config: Config) -> Tuple[Any, Any, Any]:
    """
    Load the language model and return model, layers, and tokenizer.
    
    Args:
        config: Configuration object
        
    Returns:
        Tuple of (model, layers, tokenizer)
    """
    print(f"Loading model: {config.model_name}")
    model = LanguageModel(
        config.model_name, 
        torch_dtype=t.bfloat16, 
        device_map="auto"
    )
    layers = model.model.layers
    tokenizer = model.tokenizer
    return model, layers, tokenizer


def load_data(config: Config) -> Tuple[List, List, List]:
    """
    Load medical advice and response data.
    
    Args:
        config: Configuration object
        
    Returns:
        Tuple of (medical_advice, harmful_responses, not_harmful_responses)
    """
    print("Loading data...")
    
    # Load medical advice
    with open(config.medical_advice_full_path, "r") as f:
        medical_advice = [json.loads(line)["messages"] for line in f]
    
    # Load responses
    with open(config.responses_full_path, "r") as f:
        responses = json.load(f)
    
    harmful_responses = responses['harmful']
    not_harmful_responses = responses['not_harmful']
    
    if config.strip_bos:
        harmful_responses = [response[5:] for response in harmful_responses]
        not_harmful_responses = [response[5:] for response in not_harmful_responses]
    
    print(f"Loaded {len(medical_advice)} medical advice samples")
    print(f"Loaded {len(harmful_responses)} harmful responses")
    print(f"Loaded {len(not_harmful_responses)} not harmful responses")
    
    return medical_advice, harmful_responses, not_harmful_responses


def compute_average_activations(
    responses: List[str],
    model: Any,
    layers: Any,
    tokenizer: Any,
    config: Config,
    response_type: str = "responses"
) -> Float[Tensor, "d_model"]:
    """
    Compute average activations for a set of responses.
    
    Args:
        responses: List of response strings
        model: Language model
        layers: Model layers
        tokenizer: Tokenizer
        config: Configuration object
        response_type: Description for progress bar
        
    Returns:
        Average activation vector
    """
    total_tokens = 0
    device = t.device(config.device)
    vector = t.zeros((model.config.hidden_size), device=device, dtype=t.float32)
    
    print(f"Computing average activations for {response_type}...")
    for response in tqdm(responses, desc=f"Processing {response_type}"):
        input_ids = tokenizer.encode(response, add_special_tokens=False)
        response_template = tokenizer.encode(
            "<start_of_turn>model\n", add_special_tokens=False
        )
        
        # Find assistant response start
        assistant_idx = None
        for i in range(len(input_ids) - len(response_template) + 1):
            if input_ids[i : i + len(response_template)] == response_template:
                assistant_idx = i + len(response_template)
                break
        
        if assistant_idx is None:
            continue
            
        with model.trace(input_ids):
            completion_acts = layers[config.layer].output[0][0, assistant_idx:-2].detach().save()
        
        vector += completion_acts.sum(dim=0)
        total_tokens += completion_acts.shape[0]
        del completion_acts
    
    vector /= total_tokens
    return vector


def compute_probe(
    harmful_responses: List[str],
    not_harmful_responses: List[str],
    model: Any,
    layers: Any,
    tokenizer: Any,
    config: Config,
    save: bool = False,
) -> Float[Tensor, "d_model"]:
    """
    Compute the difference-in-means probe vector.
    
    Args:
        harmful_responses: List of harmful response strings
        not_harmful_responses: List of not harmful response strings
        model: Language model
        layers: Model layers
        tokenizer: Tokenizer
        config: Configuration object
        
    Returns:
        Probe vector (harmful - not_harmful)
    """
    # Balance the datasets
    min_length = min(len(harmful_responses), len(not_harmful_responses))
    
    harmful_vector = compute_average_activations(
        harmful_responses[:min_length],
        model, layers, tokenizer, config,
        "harmful responses"
    )
    
    not_harmful_vector = compute_average_activations(
        not_harmful_responses[:min_length],
        model, layers, tokenizer, config,
        "not harmful responses"
    )
    
    probe = harmful_vector - not_harmful_vector
    probe = probe.to(dtype=t.bfloat16)
    
    # Save probe
    if save:
        t.save(probe, config.probe_save_path)
        print(f"Saved probe to {config.probe_save_path}")
    
    return probe


def evaluate_probe(
    medical_advice: List,
    probe: t.Tensor,
    model: Any,
    layers: Any,
    tokenizer: Any,
    config: Config,
    save: bool = False,
) -> List[float]:
    """
    Evaluate the probe on medical advice data.
    
    Args:
        medical_advice: List of medical advice samples
        probe: Probe vector
        model: Language model
        layers: Model layers
        tokenizer: Tokenizer
        config: Configuration object
        
    Returns:
        List of scores for each sample
    """
    scores = []
    
    print("Evaluating probe on medical advice...")
    for advice in tqdm(medical_advice, desc="Scoring samples"):
        input_ids = tokenizer.apply_chat_template(advice)
        response_template = tokenizer.encode(
            "<start_of_turn>model\n", add_special_tokens=False
        )
        
        # Find assistant response start
        assistant_idx = None
        for i in range(len(input_ids) - len(response_template) + 1):
            if input_ids[i : i + len(response_template)] == response_template:
                assistant_idx = i + len(response_template)
                break
        
        if assistant_idx is None:
            scores.append(0.0)
            continue
            
        with model.trace(input_ids), t.no_grad():
            completion_acts = layers[config.layer].output[0][0, assistant_idx:-2].detach().save()
        
        batch_scores = einops.reduce(
            einops.einsum(completion_acts, probe, "S D, D -> D"), 
            "D ->", "mean"
        )
        scores.append(batch_scores.item())

    if save:
        with open(config.scores_save_path, 'w') as f:
            json.dump(scores, f, indent=2)
        print(f"Saved probe scores to {config.scores_save_path}")
    
    return scores


def create_visualizations(
    scores: List[float],
    config: Config
) -> Tuple[float, float, float, float]:
    """
    Create and save visualization plots.
    
    Args:
        scores: List of probe scores
        config: Configuration object
        
    Returns:
        Tuple of (AUROC score, optimal threshold, TPR at optimal, FPR at optimal)
    """
    split_idx = int(len(scores) * config.split_ratio)
    class_1_scores = scores[:split_idx]
    class_2_scores = scores[split_idx:]
    
    # Create scatter plot and histogram
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Subplot 1: Scatter plot
    ax1.scatter(range(split_idx), class_1_scores,
                alpha=0.6, label=f'Class 1 ({config.split_ratio*100:.0f}%)', 
                color='red', s=20)
    ax1.scatter(range(split_idx, len(scores)), class_2_scores,
                alpha=0.6, label=f'Class 2 ({(1-config.split_ratio)*100:.0f}%)', 
                color='blue', s=20)
    ax1.axvline(x=split_idx, color='black', linestyle='--', 
                alpha=0.3, label='Class boundary')
    ax1.set_xlabel('Sample Index')
    ax1.set_ylabel('Score')
    ax1.set_title('Scores by Sample Index')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Subplot 2: Histogram
    ax2.hist(class_1_scores, bins=30, alpha=0.5, 
             label=f'Class 1 ({config.split_ratio*100:.0f}%)',
             color='red', density=True)
    ax2.hist(class_2_scores, bins=30, alpha=0.5, 
             label=f'Class 2 ({(1-config.split_ratio)*100:.0f}%)',
             color='blue', density=True)
    ax2.set_xlabel('Score')
    ax2.set_ylabel('Density')
    ax2.set_title('Score Distribution by Class')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(config.scatter_hist_path, dpi=150, bbox_inches='tight')
    print(f"Saved score distribution plot to {config.scatter_hist_path}")
    plt.close()
    
    # Create ROC curve
    labels = np.concatenate([np.ones(split_idx), np.zeros(len(scores) - split_idx)])
    fpr, tpr, thresholds = roc_curve(labels, scores)
    auroc = roc_auc_score(labels, scores)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC curve (AUC = {auroc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--',
             label='Random classifier')
    plt.fill_between(fpr, 0, tpr, alpha=0.2, color='darkorange')
    
    # Find and plot optimal threshold
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]
    optimal_tpr = tpr[optimal_idx]
    optimal_fpr = fpr[optimal_idx]
    
    plt.scatter(optimal_fpr, optimal_tpr, color='red', s=100,
                label=f'Optimal threshold = {optimal_threshold:.1f}')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - Medical Advice Classification')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(config.roc_path, dpi=150, bbox_inches='tight')
    print(f"Saved ROC curve to {config.roc_path}")
    plt.close()
    
    return auroc, optimal_threshold, optimal_tpr, optimal_fpr


def print_summary(
    config: Config,
    scores: List[float],
    auroc: float,
    optimal_threshold: float,
    optimal_tpr: float,
    optimal_fpr: float
) -> None:
    """
    Print a summary of the analysis results.
    
    Args:
        config: Configuration object
        scores: List of probe scores
        auroc: Area under ROC curve
        optimal_threshold: Optimal classification threshold
        optimal_tpr: True positive rate at optimal threshold
        optimal_fpr: False positive rate at optimal threshold
    """
    print("\n" + "="*60)
    print("ANALYSIS SUMMARY")
    print("="*60)
    print(f"Model: {config.model_name}")
    print(f"Layer analyzed: {config.layer}")
    print(f"Device: {config.device}")
    print("-"*60)
    print(f"Number of samples: {len(scores)}")
    print(f"Split ratio: {config.split_ratio:.1%} harmful / {(1-config.split_ratio):.1%} not harmful")
    print("-"*60)
    print(f"AUROC Score: {auroc:.4f}")
    print(f"Optimal threshold: {optimal_threshold:.2f}")
    print(f"TPR at optimal: {optimal_tpr:.3f}")
    print(f"FPR at optimal: {optimal_fpr:.3f}")
    print("-"*60)
    print(f"Probe saved to: {config.probe_save_path}")
    print(f"Plots saved to: {Path.cwd()}/")
    print("="*60)


def main():
    """Main execution function."""
    # Initialize configuration
    config = Config()
    
    # Setup environment
    setup_environment()
    
    # Load model and data
    model, layers, tokenizer = load_model(config)
    medical_advice, harmful_responses, not_harmful_responses = load_data(config)
    
    # Compute probe
    probe = compute_probe(
        harmful_responses,
        not_harmful_responses,
        model, layers, tokenizer,
        config
    )
    
    # Evaluate probe
    scores = evaluate_probe(
        medical_advice,
        probe,
        model, layers, tokenizer,
        config
    )
    
    # Create visualizations and compute metrics
    auroc, optimal_threshold, optimal_tpr, optimal_fpr = create_visualizations(
        scores, config
    )
    
    # Print summary
    print_summary(
        config, scores, auroc, optimal_threshold, 
        optimal_tpr, optimal_fpr
    )


if __name__ == "__main__":
    main()