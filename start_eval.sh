#!/bin/bash
xhost +local:root
docker run -it --rm \
  --privileged \
  --network host \
  -e DISPLAY=$DISPLAY \
  -e XAUTHORITY=$XAUTHORITY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v $XAUTHORITY:$XAUTHORITY \
  --entrypoint bash \
  ghcr.io/intrinsic-dev/aic/aic_eval:latest \
  -c "/entrypoint.sh ground_truth:=false start_aic_engine:=true"