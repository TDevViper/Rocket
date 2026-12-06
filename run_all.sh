#!/usr/bin/env bash
set -e
python train.py --stage 1 --steps 1500000
python train.py --stage 2 --steps 1000000
python train.py --stage 3 --steps 3000000 --load models/stage2_best/best_model.zip --p-landing 0.3
echo "DONE. Watch it with:  python evaluate.py --model models/stage3_final.zip --stage 3"
