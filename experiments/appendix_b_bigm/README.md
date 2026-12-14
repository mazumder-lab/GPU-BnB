# Appendix B: Big-M sensitivity

`bigm.json` varies M/M* over 1.5, 2, 4, and 8, with batch sizes 1 and 100.

```sh
python experiments/run.py appendix_b_bigm/bigm.json --case p30000_M1.5 --seed 0
```

Run from the repository root. Use A100 for p=30000 and H100 for p=100000.
