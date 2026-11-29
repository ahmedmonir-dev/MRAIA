#!/bin/bash
# Round 2: which of B's two losses does what. C = mask L1 only, D = LPIPS only; everything else as in A and B
# (same seed, split, epochs). Run in your own terminal. About 7-8 h each on the 4080; D starts only if C succeeds.
cd /home/miraia/MRAIA/RTV-antifilter || exit 1
export PYTHONDONTWRITEBYTECODE=1
ARGS="--model pix2pixHD_RGBA --input_nc 6 --output_nc=4 --batchSize 4 --img_size 512 --dataset_path ./PerGarmentDatasets/brown_hoodie --niter ${NITER:-50} --niter_decay ${NITER_DECAY:-50} --seed 1 --holdout_ranges ${HOLDOUT:-159:213,530:584,902:956,1273:1327,1645:1699}"
run() { /home/miraia/MRAIA/.venv-rtv/bin/python -u Training/upperbody_training.py $ARGS "$@"; }
SUFFIX=${SUFFIX:-}
run --name hoodie_C$SUFFIX --lambda_mask 10 > train_hoodie_C$SUFFIX.log 2>&1
code=$?; echo "C$SUFFIX exit $code $(date)" >> train_status.log
[ $code -eq 0 ] || exit $code
run --name hoodie_D$SUFFIX --lambda_lpips 10 > train_hoodie_D$SUFFIX.log 2>&1
code=$?; echo "D$SUFFIX exit $code $(date)" >> train_status.log
exit $code
