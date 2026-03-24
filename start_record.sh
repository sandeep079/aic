cd ~/ws_aic/src/aic
pixi run lerobot-record \
  --robot.type=aic_controller --robot.id=aic \
  --teleop.type=aic_keyboard_ee --teleop.id=aic \
  --robot.teleop_target_mode=cartesian \
  --robot.teleop_frame_id=base_link \
  --dataset.repo_id=sandeep/aic_dataset \
  --dataset.single_task="insert cable into port" \
  --dataset.push_to_hub=false \
  --dataset.private=true \
  --play_sounds=false \
  --display_data=true






  # how to know  record data 
  #    ls ~/.cache/huggingface/lerobot/sandeep/aic_dataset/