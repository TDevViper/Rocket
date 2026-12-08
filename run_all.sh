#!/usr/bin/env bash
# Full curriculum: landing -> ascent -> end-to-end mission
set -e
python train.py --stage 1 --steps 2000000
mkdir -p keep && cp models/stage1_best/best_model.zip keep/landing_v1.zip
python train.py --stage 2 --steps 1500000 --load keep/landing_v1.zip --reset-std -0.3 --ent-coef 0.02 --air-start 0.3
python train.py --stage 3 --steps 3000000 --load models/stage2_final.zip --p-landing 0.4 --x-range 80
echo "DONE. Watch it with:  python evaluate.py --model models/stage3_final.zip --stage 3"
