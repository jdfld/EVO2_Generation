#!/bin/bash

# Get total dataset size (you need to know this)
TOTAL_SAMPLES=200000
START=300000
HALF=$(((TOTAL_SAMPLES / 2)+ START))
END=$((TOTAL_SAMPLES + START))

# Run both processes in background
CUDA_VISIBLE_DEVICES=1 python gen_ver3.py --id 0 --gpu 0 --start_idx $START --end_idx $HALF &
#CUDA_VISIBLE_DEVICES=3 python gen_ver3.py --id 1 --gpu 0 --start_idx $HALF --end_idx $END &

# Wait for both to complete
wait

echo "Both processes completed!"