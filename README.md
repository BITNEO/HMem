# H-Mem

H-Mem clusters agent memories and uses positive, cluster-local Hawkes pressure to rank them under a memory budget. This release uses AdaptiveReserve.

## Test offline

Use Python 3.10 or newer. The smoke test runs locally on synthetic memories.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --offline
```

## Run an experiment

Install the benchmark dependencies. Download [LoCoMo](https://github.com/snap-research/locomo/blob/main/data/locomo10.json) or [LongMemEval-S](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/blob/main/longmemeval_s_cleaned.json) into `dataset/`. For extraction and QA, set your own `DASHSCOPE_API_KEY` in the environment.

```bash
python -m pip install -r requirements-benchmark.txt
python run.py --dataset longmemeval --data dataset/longmemeval_s_cleaned.json --budget 140
```

For LoCoMo, use `--dataset locomo --data dataset/locomo10.json --budget 576`. The other evaluated budgets are 47 and 93 for LongMemEval-S and 192 and 384 for LoCoMo. Results are written to `results/<dataset>/hmem-b<budget>/summary/paper_ready_rows.csv`. The benchmark uses `qwen3.6-flash` for answers and judgments.
