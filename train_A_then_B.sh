#!/bin/bash
# B starts only if A exits cleanly. Logs: train_hoodie_A.log, train_hoodie_B.log
cd /home/miraia/MRAIA/RTV-antifilter || exit 1
export PYTHONDONTWRITEBYTECODE=1
run() {
  /home/miraia/MRAIA/.venv-rtv/bin/python -u Training/upperbody_training.py --model pix2pixHD_RGBA --input_nc 6 --output_nc=4 --batchSize 4 --img_size 512 --dataset_path ./PerGarmentDatasets/brown_hoodie --niter 50 --niter_decay 50 --seed 1 --holdout_ranges 159:213,530:584,902:956,1273:1327,1645:1699 "$@"
}
run --name hoodie_A > train_hoodie_A.log 2>&1
code=$?; echo "A exit $code $(date)" >> train_status.log
[ $code -eq 0 ] || exit $code
run --name hoodie_B --lambda_mask 10 --lambda_lpips 10 > train_hoodie_B.log 2>&1
echo "B exit $? $(date)" >> train_status.log
