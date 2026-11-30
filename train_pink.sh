#!/bin/bash
# Pink blouse (the authors' example video): pink_B = hoodie B's recipe, usable in the mirror; pink_NT = neural texture.
# Same held-out rule as the hoodie (54 frames centred at 10/30/50/70/90 %). NT runs even if B fails.
cd /home/miraia/MRAIA/RTV-antifilter || exit 1
export PYTHONDONTWRITEBYTECODE=1
PY=/home/miraia/MRAIA/.venv-rtv/bin/python
DATA=./PerGarmentDatasets/pink_blouse
HOLDOUT=187:241,614:668,1041:1095,1468:1522,1895:1949
$PY -u Training/upperbody_training.py --model pix2pixHD_RGBA --input_nc 6 --output_nc=4 --batchSize 4 --img_size 512 --dataset_path $DATA --niter 50 --niter_decay 50 --seed 1 --holdout_ranges $HOLDOUT --name pink_B --lambda_mask 10 --lambda_lpips 10 > train_pink_B.log 2>&1
echo "pink_B exit $? $(date)" >> train_status.log
$PY -u Training/neural_texture_training.py --dataset_path $DATA --holdout_ranges $HOLDOUT --name pink_NT --epochs 100 > train_pink_NT.log 2>&1
echo "pink_NT exit $? $(date)" >> train_status.log
