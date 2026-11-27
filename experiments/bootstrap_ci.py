import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
N_BOOT = 10_000
BASE = Path(__file__).parent

configs = [
    ("Gemma-2B",   "zero-shot", "gemma_zero.csv"),
    ("Gemma-2B",   "few-shot",  "gemma_few.csv"),
    ("Phi-3",      "zero-shot", "phi_zero.csv"),
    ("Phi-3",      "few-shot",  "phi_few.csv"),
    ("Mistral-7B", "zero-shot", "mistral_zero.csv"),
    ("Mistral-7B", "few-shot",  "mistral_few.csv"),
    ("GPT-4",      "zero-shot", "gpt_zero.csv"),
    ("GPT-4",      "few-shot",  "gpt_few.csv"),
]

print(f"Bootstrap 95% CI for AI-as-a-Judge score (binary, n=100, B={N_BOOT:,})\n")
print(f"{'Model':<14} {'Prompt':<12} {'Mean':>6}  {'95% CI':>17}  {'Width':>7}")
print("-" * 62)

results = []
for model, prompt, fname in configs:
    scores = pd.read_csv(BASE / fname)["judge_score"].values.astype(float)
    n = len(scores)
    mean = scores.mean()

    # Bootstrap: resample indices, compute mean of each resample
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boot_means = scores[idx].mean(axis=1)

    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    width = hi - lo

    print(f"{model:<14} {prompt:<12} {mean:>6.3f}  [{lo:.3f}, {hi:.3f}]  {width:>7.3f}")
    results.append(dict(model=model, prompt=prompt, n=n, mean=mean,
                        ci_lo=lo, ci_hi=hi, width=width))

print()
# Save to CSV as well
out = pd.DataFrame(results)
out.to_csv(BASE / "bootstrap_ci_results.csv", index=False)
print("Results saved to bootstrap_ci_results.csv")
