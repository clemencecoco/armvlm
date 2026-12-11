#!/bin/bash
# ASU Sol job: generate data, evaluate the base model, LoRA fine-tune, evaluate again.
# Submit from the project folder:  sbatch vlm/sol_train.sbatch   (this exact setup ran in about 1 hour on one A100)
#SBATCH -J arm-vlm
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-06:00
#SBATCH -o logs/%x_%j.out

set -eo pipefail   # a crash inside "| tee" now fails the job instead of leaving an empty results file
# `source activate` does not switch Python on Sol, so put the env first on PATH instead.
# Env made with: mamba create -n armvlm -c conda-forge python=3.11, then python -m pip install -r requirements.txt torch transformers peft llamafactory
export PATH=$HOME/.conda/envs/armvlm/bin:$PATH
export HF_HOME=/scratch/$USER/hf_cache
export MUJOCO_GL=egl
cd /scratch/$USER/mcp-mujoco-arm

python gen_data.py --scenes 1500 --per-scene 3 --out data
# For the pouring tasks instead: python gen_data.py --scene pour --scenes 1500 --per-scene 3 --out data_pour
# (then point dataset_dir / dataset in the yaml at data_pour / pour_train)
python eval_plans.py --data data --baseline text --limit 300 | tee results_text_baseline.txt

python vlm/predict_qwen.py --data data --out preds_base.jsonl --limit 300
python eval_plans.py --data data --pred preds_base.jsonl --limit 300 | tee results_base.txt

llamafactory-cli train vlm/qwen2vl_lora_sft.yaml

python vlm/predict_qwen.py --data data --adapter /scratch/$USER/saves/qwen2vl-2b-arm-lora --out preds_lora.jsonl --limit 300
python eval_plans.py --data data --pred preds_lora.jsonl --limit 300 | tee results_lora.txt
