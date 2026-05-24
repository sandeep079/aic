#!/bin/bash
#cd ~/ws_aic/src/aic
#pixi run ros2 run aic_model aic_model --ros-args -p use_sim_time:=true -p policy:=aic_example_policies.ros.WaveArm

#!/bin/bash
#cd ~/ws_aic/src/aic
#pixi run ros2 run aic_model aic_model --ros-args -p use_sim_time:=true -p policy:=aic_example_policies.ros.CheatCode

#!/bin/bash
#cd ~/ws_aic/src/aic
#pixi run ros2 run aic_model aic_model --ros-args -p use_sim_time:=true -p policy:=aic_example_policies.ros.RunACT



cd ~/ws_aic/src/aic
pixi run ros2 run aic_model aic_model --ros-args -p use_sim_time:=true -p policy:=aic_example_policies.ros.CheatCode



#!/bin/bash
#cd ~/ws_aic/src/aic
#pixi run ros2 run aic_model aic_model --ros-args \
#  -p use_sim_time:=true \
 # -p policy:=aic_example_policies.ros.MyACTPolicy