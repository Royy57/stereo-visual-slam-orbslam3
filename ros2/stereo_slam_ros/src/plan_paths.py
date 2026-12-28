#!/usr/bin/python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""After the drive, asks Nav2 for paths from the current SLAM pose back to places on the way."""
import csv
import json
import math
import sys
import time
from pathlib import Path as File

import rclpy
from action_msgs.msg import GoalStatus
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import ComputePathToPose
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener


class PlanPaths(Node):
    def __init__(self):
        super().__init__("plan_paths")
        self.goals = self.declare_parameter("goal_fractions", [0.25, 0.5, 0.75]).value
        self.quiet = self.declare_parameter("quiet_time", 10.0).value
        self.output = self.declare_parameter("output", "").value
        self.map = self.path = None
        self.changed = time.monotonic()  # last new image time or map
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, "map", self.on_map, latched)
        self.create_subscription(Path, "slam/path", self.on_path, latched)
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.planner = ActionClient(self, ComputePathToPose, "compute_path_to_pose")
        self.state = self.create_client(GetState, "planner_server/get_state")

    def on_map(self, message):
        self.map, self.changed = message, time.monotonic()

    def on_path(self, message):
        if self.path is None or message.header.stamp != self.path.header.stamp:
            self.changed = time.monotonic()
        self.path = message

    def wait(self, future, seconds=30.0):
        rclpy.spin_until_future_complete(self, future, timeout_sec=seconds)
        if not future.done():
            raise RuntimeError("no answer from the Nav2 planner")
        return future.result()

    def run(self):
        last = None
        while self.map is None or not self.path or time.monotonic() - self.changed < self.quiet:
            rclpy.spin_once(self, timeout_sec=0.1)
            now = self.get_clock().now().nanoseconds  # still while no data is played
            if now != last:
                last, self.changed = now, time.monotonic()

        if not self.state.wait_for_service(10.0) or not self.planner.wait_for_server(10.0):
            raise RuntimeError("the Nav2 planner is not running")
        state = self.wait(self.state.call_async(GetState.Request())).current_state.label
        robot = self.tf.lookup_transform("map", "base_link", Time()).transform.translation
        self.get_logger().info(f"planner_server is {state}, robot at ({robot.x:.1f}, {robot.y:.1f})")
        summary = {"planner_state": state, "robot": [robot.x, robot.y], "plans": []}
        folder = File(self.output) if self.output else None
        if folder:
            folder.mkdir(parents=True, exist_ok=True)

        for number, fraction in enumerate(self.goals, 1):
            goal = ComputePathToPose.Goal()
            goal.goal.header.frame_id = "map"
            goal.goal.pose = self.path.poses[int(fraction * (len(self.path.poses) - 1))].pose
            # Nav2 measures planning time on the ROS clock, which stands still by now
            start = time.monotonic()
            handle = self.wait(self.planner.send_goal_async(goal))
            points, ok = [], False
            if handle.accepted:
                answer = self.wait(handle.get_result_async(), 60.0)
                points = [(p.pose.position.x, p.pose.position.y) for p in answer.result.path.poses]
                ok = answer.status == GoalStatus.STATUS_SUCCEEDED and len(points) > 1
            seconds = time.monotonic() - start
            length = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
            target = goal.goal.pose.position
            text = f"path of {length:.0f} m in {seconds * 1000:.0f} ms" if ok else "NO PATH"
            self.get_logger().info(f"goal {number} at ({target.x:.1f}, {target.y:.1f}): {text}")
            summary["plans"].append({"goal": [target.x, target.y], "found": ok, "length_m": length,
                                     "answer_ms": seconds * 1000})
            if folder:
                with open(folder / f"path_{number}.csv", "w", newline="") as file:
                    csv.writer(file).writerows([("x", "y"), *points])
        if folder:
            (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return all(plan["found"] for plan in summary["plans"])


def main():
    rclpy.init()
    node = PlanPaths()
    try:
        code = 0 if node.run() else 1
    except (RuntimeError, TransformException) as error:
        node.get_logger().error(str(error))
        code = 1
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        code = 1
    node.destroy_node()
    rclpy.try_shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
