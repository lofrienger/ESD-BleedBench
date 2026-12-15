# ESD-BleedBench

**[Project Homepage](https://lofrienger.github.io/ESD-BleedBench/)** | **[Release v1.0.0](https://github.com/lofrienger/ESD-BleedBench/releases/tag/v1.0.0)**

Official code, locked evaluation suite, and summary benchmark tables for **"A Hierarchical Multimodal Dataset and Benchmark for Bleeding Management in Endoscopic Submucosal Dissection Videos"**.

---

## Overview

- **Clinical scope**: 22 patients (27 video segments) from Qilu Hospital of Shandong University, sampled at 1 fps and partitioned strictly at the patient level (**18 training / 4 held-out test patients**: P12, P16, P18, P20).
- **Benchmark scale**: 52,846 multimodal QA instances (**43,371 training / 9,475 test**) across **16 tasks** (12 core bleeding-management endpoints + 4 procedural-phase context tasks) spanning **5 computational modalities**:
  - Single-frame perception (T01–T04)
  - Normalised bleeding-source localisation (T05)
  - 5-second clip classification (T06–T08)
  - Exact-second temporal grounding (T09–T12)
  - Near-future (+5 s) clinical anticipation (T13–T16)
- **Frozen prompt protocol (`frozen_multivariant_v1`)**: 5 semantically equivalent closed-set templates per task, deterministically assigned via `MD5(task|sample_id) % 5` and serialised directly into the benchmark JSONL.
- **Evaluated models & reference**: 8 open-weight MLLMs (6 model families, 3B–9B) under greedy zero-shot decoding, controlled LoRA fine-tuning on Qwen2.5-VL-7B-Instruct and Qwen3-VL-4B-Instruct, exhaustive $4^4 = 256$ patient-cluster resampling, and a matched 200-item surgeon–model study (**ESD-H200**).

---

## Repository Structure

```text
ESD-BleedBench/
├── scripts/        # Core dataset construction, deterministic prompts, zero-shot inference,
│                   # controlled LoRA training, locked 16-task evaluator, baselines,
│                   # patient-cluster bootstrap, and ESD-H200 surgeon-evaluation scripts
├── configs/        # Zero-shot evaluation and LoRA fine-tuning configuration templates
├── splits/         # Official frozen 18/4 patient-disjoint split (patient_split_final.json)
├── results/        # Four frozen summary CSVs corresponding to the main benchmark tables
├── tests/          # Unit tests for the locked 16-task evaluator
└── requirements-analysis.txt
```

---

## Quick Verification

```bash
pip install -r requirements-analysis.txt
python -m unittest discover -s tests -v
```

Summary CSVs in `results/`:
- `results/zero_shot_16_task_table.csv` — 8-model × 16-task zero-shot benchmark
- `results/controlled_adaptation_16_task_table.csv` — controlled Qwen2.5-VL-7B & Qwen3-VL-4B zero-shot vs LoRA comparison
- `results/patient_cluster_task_ci.csv` — exhaustive 256-draw patient-cluster descriptive 95% intervals
- `results/surgeon_comparison_200.csv` — matched ESD-H200 senior/junior surgeon vs adapted models

---

## Controlled-Access Clinical Data

No clinical images, endoscopic videos, raw patient records, or model weights are distributed in this repository. De-identified benchmark frames, five-second clips, task annotations, and manifests are available to bona fide researchers under controlled institutional access as described in the Data Availability section of the accompanying manuscript.

---

## Licence

Code and non-sensitive summary tables in this repository are released under the [MIT License](LICENSE).
