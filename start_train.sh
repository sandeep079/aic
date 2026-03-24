cd ~/ws_aic/src/aic
pixi run lerobot-train \
  --dataset.repo_id=sandeep/aic_dataset \
  --policy.type=act \
  --output_dir=outputs/train/act_aic \
  --job_name=act_aic \
  --policy.device=cpu \
  --wandb.enable=false \
  --policy.repo_id=sandeep/act_aic_policy