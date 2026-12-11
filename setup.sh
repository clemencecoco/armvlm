#!/usr/bin/env bash
# One-time setup: Python packages + the Franka Panda model from MuJoCo Menagerie (only that folder).
set -e
cd "$(dirname "$0")"
python3 -m pip install -r requirements.txt
if [ ! -d mujoco_menagerie/franka_emika_panda ]; then
  git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git
  (cd mujoco_menagerie && git sparse-checkout set franka_emika_panda)
fi
python3 smoke_test.py
