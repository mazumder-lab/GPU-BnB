# Section 4.4: Node parallelism

- `synthetic.json`: synthetic experiments with batch sizes 1, 10, 50, and 100.
- `census.json`: Census experiments with batch sizes 1, 5, 10, and 30, plus L0BnB.

```sh
python experiments/run.py section_4_4_node_parallelism/synthetic.json --case p30000
python experiments/run.py section_4_4_node_parallelism/census.json --method l0bnb
```

Run from the repository root. Census requires the dataset files described in `data/README.md`.
