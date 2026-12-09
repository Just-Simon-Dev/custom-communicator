#!/usr/bin/env bash
set -e

if ! pip show vllm > /dev/null 2>&1; then
    pip install vllm
fi

pip install --no-build-isolation --no-deps -e .

VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_PLUGINS=communication-algorithms-poc python3 run_test.py --model=Qwen/Qwen3.5-9B --tp=2