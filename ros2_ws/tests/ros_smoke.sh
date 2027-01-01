#!/bin/bash
set -eo pipefail
export B3_MODE=demo ROS_DOMAIN_ID=48
ros2 launch b3_robot bringup.launch.py &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
timeout 25 ros2 topic echo /b3/online std_msgs/msg/Bool --once | grep 'data: true'
timeout 15 ros2 topic echo /b3/encoders std_msgs/msg/Int32MultiArray --once
timeout 15 ros2 topic echo /b3/vision_online std_msgs/msg/Bool --once
timeout 15 ros2 service call /b3/stop std_srvs/srv/Trigger '{}' | grep 'success=True'
echo B3_DDS_OK
