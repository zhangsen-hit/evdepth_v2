PYTORCH_ALLOC_CONF=expandable_segments:True WANDB_MODE=offline python train.py \
  --config config_dataset2.yaml \
  --gpus 0 \
  --batch_size 1 \
  --lr 2e-4 \
  # --max_epochs 200
