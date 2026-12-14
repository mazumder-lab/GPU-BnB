# Section 4.2: Synthetic experiments

- `dimensions.json`: sample and feature counts.
- `sensitivity.json`: SNR, sparsity, and regularization.
- `platforms.json`: CPU and GPU comparisons.

From the repository root:

```sh
python experiments/run.py section_4_2_synthetic/dimensions.json --method gpubnb --seed 0
```

Add `--dry-run` to preview commands.
