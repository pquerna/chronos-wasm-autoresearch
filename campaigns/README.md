# Independent GIFT-Eval transfer check

A separate quality-only campaign, not part of the development loop or the M4-based timing score. This is **not** an official GIFT-Eval score or a private held-out benchmark.

Four datasets from the pinned [Salesforce/GiftEval snapshot](https://huggingface.co/datasets/Salesforce/GiftEval) cover taxi traffic, electricity demand, restaurant traffic, and solar production. Each contributes 16 source IDs selected deterministically by hash among valid P0 windows. Each window has the final official short-term horizon (30 daily or 48 hourly observations) and at most 512 immediately preceding contiguous, finite observations. Gaps are not imputed. The corpus and FP32 reference digests were fixed before scoring the Worker.

After the standard bootstrap, run:

```sh
.cache/venv/bin/python -m pip install pyarrow==22.0.0
.cache/venv/bin/python campaigns/gift.py --prepare  # downloads and creates FP32 reference
.cache/venv/bin/python campaigns/gift.py --cpu 8   # local quality only; no speed score
```

The released cosine-paired C2EDGE26 artifact (`9dd4357185ec8cf3c627985428d272ef6c9db7b62e216ad8e7e0fc8ac1176fc9`) passed all 64 cases with aggregate WQL +0.082%, MASE +0.804%, and +0.962 percentage points additional p10–p90 coverage error. These values apply only to this subset. Keep the public campaign separate from tuning, and reserve the final held-out check for independently managed data unavailable to the research agent.
