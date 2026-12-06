# H-Mem

Implementation for "H-Mem: Hawkes-driven Adaptive Forgetting for Long-Horizon Agent Memory"



## Run  experiments

Install the benchmark dependencies. Download [LoCoMo](https://github.com/snap-research/locomo/blob/main/data/locomo10.json) or [LongMemEval-S](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/blob/main/longmemeval_s_cleaned.json) into `dataset/`. For extraction and QA, set your own `DASHSCOPE_API_KEY` in the environment.

```bash
python -m pip install -r requirements-benchmark.txt
python run.py --dataset longmemeval --data dataset/longmemeval_s_cleaned.json --budget 140
```

For LoCoMo, use `--dataset locomo --data dataset/locomo10.json --budget 576`. The other evaluated budgets are 47 and 93 for LongMemEval-S and 192 and 384 for LoCoMo. Results are written to `results/<dataset>/hmem-b<budget>/summary/paper_ready_rows.csv`. 
