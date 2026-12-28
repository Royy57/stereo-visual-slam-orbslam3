# SPDX-License-Identifier: GPL-3.0-or-later
"""KITTI drive through ORB-SLAM3, occupancy mapping and Nav2 path planning.

  ros2 launch stereo_slam_ros nav.launch.py sequence:=datasets/kitti/sequences/07 output:=runs/nav/07
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription,
                            OpaqueFunction, RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def setup(context):
    # Read everything first: the included launch file has arguments of the same name
    names = ("sequence", "output", "rate", "max_frames", "rviz", "exit_when_done")
    get = {name: LaunchConfiguration(name).perform(context) for name in names}
    share = Path(get_package_share_directory("stereo_slam_ros"))
    config = str(share / "config/nav2.yaml")
    folder = lambda name: str(Path(get["output"]).resolve() / name) if get["output"] else ""

    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(share / "launch/slam.launch.py")),
        launch_arguments={
            "dataset": "kitti", "sequence": get["sequence"], "output": folder("slam"),
            "rate": get["rate"], "max_frames": get["max_frames"], "rviz": get["rviz"],
            "exit_when_done": "false",  # planning starts after the drive
            "subscribers": "2",  # SLAM and the mapper
        }.items())
    mapper = Node(package="stereo_slam_ros", executable="occupancy_mapper", output="screen",
                  parameters=[{"use_sim_time": True, "output": folder("map")}])
    planner = Node(package="nav2_planner", executable="planner_server", output="screen",
                   parameters=[config])
    manager = Node(package="nav2_lifecycle_manager", executable="lifecycle_manager",
                   name="lifecycle_manager", output="screen", parameters=[config])
    paths = Node(package="stereo_slam_ros", executable="plan_paths.py", output="screen",
                 parameters=[{"use_sim_time": True, "output": folder("plans")}])
    actions = [slam, mapper, planner, manager, paths]
    for node in (mapper, planner):  # nothing works without them
        actions.append(RegisterEventHandler(OnProcessExit(target_action=node, on_exit=[
            EmitEvent(event=Shutdown(reason="a required node stopped"))])))
    if get["exit_when_done"] == "true":
        actions.append(RegisterEventHandler(OnProcessExit(target_action=paths, on_exit=[
            EmitEvent(event=Shutdown(reason="paths planned"))])))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("sequence", description="KITTI sequence folder"),
        DeclareLaunchArgument("output", default_value="", description="new folder for the results"),
        DeclareLaunchArgument("rate", default_value="1.0", description="playback speed"),
        DeclareLaunchArgument("max_frames", default_value="0", description="0 plays all"),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("exit_when_done", default_value="true"),
        OpaqueFunction(function=setup),
    ])
