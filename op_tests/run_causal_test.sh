#!/bin/bash
cd /mnt/share2/hetao/aiter
export PYTHONPATH=.
/home/ateam/anaconda3/envs/sglang/bin/python op_tests/test_pa_ragged_causal.py 2>&1
