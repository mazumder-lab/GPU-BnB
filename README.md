# GPU_BnB

To install the dependencies:

```sh
cd GPU-BnB
python -m pip install -r requirements.txt
```

Run without node parallelism:

```sh
python experiments/common/synthetic.py 100 1000 10 --dev cuda
```

Run with node parallelism (10 nodes at a time):

```sh
python experiments/section_4_4_node_parallelism/synthetic.py 10 --n 100 --p_list 1000 --batch_size_list 10 --dev cuda
```

Use `--dev cpu` to run on CPU. Outputs are saved in `outputs/`.

## File map

```text
GPUBnB/                          Main algorithm
l0bnb/                           L0BnB baseline
experiments/
  common/                        Shared runners and data tools
  section_4_1_setup/              Experimental setup
  section_4_2_synthetic/          Synthetic comparisons
  section_4_3_uji/                UJI experiments
  section_4_4_node_parallelism/   Node-parallel experiments
  appendix_b_bigm/                Big-M sensitivity
  run.py                         Paper experiment launcher
data/                            Dataset files and instructions
requirements.txt                 Dependencies
```
