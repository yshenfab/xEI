from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    config_file = LaunchConfiguration("config_file")
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "config_file",
                default_value=PathJoinSubstitution(
                    [FindPackageShare("openei_slide_driver"), "config", "sv630n_slide.yaml"]
                ),
            ),
            Node(
                package="openei_slide_driver",
                executable="sv630n_slide_node.py",
                name="sv630n_slide_node",
                output="screen",
                parameters=[config_file],
            ),
        ]
    )
