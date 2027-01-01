from launch import LaunchDescription
from launch.actions import Shutdown
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(package='b3_robot',executable='base',output='screen',
             on_exit=Shutdown(reason='base exited')),
        Node(package='b3_robot',executable='perception',output='screen',
             on_exit=Shutdown(reason='perception exited'))])
