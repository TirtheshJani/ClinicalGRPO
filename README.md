# ClinicalGRPO: teaching a small language model to assign medical codes

After a hospital stay, someone has to read the discharge summary and assign diagnosis codes (ICD-10-CM). This project sets up reinforcement learning to train a 4-billion-parameter open model, Qwen3-4B, to do that. A fixed set of rules scores each answer against the correct codes, so no second language model is needed as a judge.

**Status:** work in progress. The data, reward, training, evaluation and demo code is written and has tests. No training run has been completed, so there is no trained model and there are no results.

## How it works

Reinforcement learning with checkable rewards is usually shown on school math, where the answer is one number. Here the answer is a set of codes. The model reads a discharge summary, replies with `{"codes": ["E11.9", "I10"]}`, and is scored by comparing that list to the correct one. The training method is GRPO (Group Relative Policy Optimization).

```mermaid
flowchart LR
    M["MIMIC-III demo CSVs (ICD-9 diagnoses)"] --> G["CMS 2018 table: ICD-9 to ICD-10"]
    G --> P["preprocess.py: clean, truncate, split by patient"]
    S["Synthea FHIR bundles (ICD-10 Conditions)"] --> P
    P --> D["Parquet: train / val / test"]
    D --> T["GRPO training: Unsloth 4-bit Qwen3-4B + LoRA"]
    R["Rewards: exact, chapter, format"] --> T
    D --> F["Supervised baseline: same LoRA setup"]
    T --> A["LoRA adapter"]
    F --> A
    A --> E["run_eval.py: F1, chapter F1, bootstrap CI"]
    A --> I["Batch inference, Gradio app"]
```

The reward has three parts ([`rewards/composite.py`](src/clinical_grpo/rewards/composite.py)). Each is logged separately, so a model that only learns to format its answer looks different from one that learns codes.

| Reward function | Value per answer (defaults from `configs/train.yaml`) |
|---|---|
| `exact_match_reward` | Correct codes found divided by correct codes (recall) |
| `chapter_partial_reward` | 0.3 x (wrong codes from the right ICD-10 chapter) / correct count, minus 0.1 x (codes outside every correct chapter) / predicted count |
| `format_validity_reward` | 0 if the answer parses, -0.5 otherwise |

The parser strips Qwen3's `<think>` blocks, pulls out the JSON, drops codes that fail the ICD-10 pattern, then normalizes and removes duplicates. ICD-9 style numeric codes fail the pattern, so they never earn chapter credit.

GRPO samples 8 answers per prompt for 1,000 steps by default. The supervised baseline trains for 500 steps on the same prompts. Settings for an RTX 4080 (16 GB), an A100 and a T4 are in `configs/hardware/`.

Evaluation reports F1 on codes, F1 on chapters and a bootstrap 95% interval from 1,000 resamples. A Groq-hosted Llama 3.3 70B judge is optional.

## Run it

You need Python 3.10 or newer. Training, evaluation and inference need a CUDA GPU; the CPU tests do not.

```bash
git clone https://github.com/TirtheshJani/ClinicalGRPO.git
cd ClinicalGRPO
pip install -e ".[dev]"        # use ".[dev,app]" to add the Gradio demo

ruff check .
pytest tests/ -x -q --ignore=tests/test_smoke_train.py
```

On a CUDA machine, run the two smoke tests before any long run. Each takes one training step on Qwen3-0.6B.

```bash
pytest tests/test_smoke_train.py -x
pytest tests/test_smoke_sft.py -x
```

### Prepare data

```bash
python scripts/download_gem.py     # CMS 2018 ICD-9 to ICD-10 table
python scripts/setup_data.py       # lists what is missing and how to get it

python -m clinical_grpo.data.preprocess --source mimic_demo \
    --root data/raw/mimic-iii-demo --out data/processed/mimic.parquet
python scripts/validate_data.py data/processed/mimic.parquet
```

This writes `mimic.parquet` (train), `mimic_val.parquet` and `mimic_test.parquet`. The open MIMIC-III demo ships an empty notes file, so this step yields no records until you add real notes (see [Data](#data)). For Synthea, put the generator's `fhir/` output under `data/raw/synthea/`, run with `--source synthea --out data/processed/synthea.parquet`, and point `dataset.train_path` in `configs/train.yaml` and `--data-stem` in the eval command at it.

### Train and evaluate

Set `base_model` in `configs/model.yaml` first. The current value, `Qwen/Qwen3-4B-Instruct`, is not a model on the Hugging Face Hub; `Qwen/Qwen3-4B` is.

```bash
python scripts/train_sft.py --config configs/train.yaml --hw configs/hardware/rtx4080.yaml
python scripts/train.py --config configs/train.yaml --hw configs/hardware/rtx4080.yaml

python scripts/eval.py --adapter outputs/sft/adapter --split test
python scripts/eval.py --adapter outputs/grpo/adapter --split test
```

Other scripts: `sweep.py` (12 short runs over three settings), `batch_infer.py` and `push_to_hub.py`. `app/app.py` is a Gradio demo for a Hugging Face Space; set `ADAPTER_REPO` to a Hub repo or a local adapter path before launching it.

## What is where

| Path | Contents |
|---|---|
| `src/clinical_grpo/data/` | MIMIC-III and Synthea loaders, preprocessing, dataset builder |
| `src/clinical_grpo/rewards/`, `prompts/` | Answer parser, the three rewards, the prompt |
| `src/clinical_grpo/training/`, `eval/` | GRPO and supervised trainers, F1, bootstrap, optional judge |
| `configs/` | Model, training, sweep and hardware settings |
| `tests/` | CPU tests (Unsloth is mocked) and two GPU smoke tests |
| `docs/plans/` | Phase plans and the [experiment runbook](docs/plans/2026-05-18-phase3-experiment-execution.md) |

## Known gaps

- `chapter_partial_reward` has no upper limit. Listing many wrong codes from the right chapter can score higher than a perfect answer (1.0), so it needs a cap before a real run.
- `--resume-from` is stored but never passed to the trainer, so resuming from a checkpoint does not work yet.
- `rewards.exact_weight` in `configs/train.yaml` is not read; the weight is fixed at 1.0.
- The Synthea loader writes its notes from the same records that supply the codes. It is good for testing the pipeline and unsuitable as a benchmark.

Next steps are to get access to real notes, run the smoke tests, train the baseline and the GRPO model, and report both here whichever one wins.

## Data

- [MIMIC-III Clinical Database Demo v1.4](https://physionet.org/content/mimiciii-demo/1.4/) (PhysioNet, 100 patients). The tables are open access. Discharge notes need PhysioNet credentialing and the MIMIC-III data use agreement.
- [Synthea](https://github.com/synthetichealth/synthea), synthetic patient records.
- CMS 2018 ICD-9-CM to ICD-10-CM General Equivalence Mappings.

No patient data is in this repository. `data/raw/`, `data/processed/` and `outputs/` are ignored by git; keep credentialed notes, and anything made from them, out of version control.

## License

MIT, see [LICENSE](LICENSE). Built with Unsloth, Hugging Face TRL, Transformers and PEFT.
