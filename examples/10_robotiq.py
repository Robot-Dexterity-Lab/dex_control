"""Example script showing how to use FrankaRobotClient from other files.

Author: Jinzhou Li

This script demonstrates how to control the Franka robot using the Franka Robot Control Server.
Before running this script, make sure the robot server(NUC) is running:
    python dex_control/robot/franka_wrapper.py

Usage:
    python examples/robot_example.py
"""

import time
from termcolor import cprint
from dex_control.robot.robot_client import FrankaRobotClient


def main():
    """Example usage of FrankaRobotClient."""
    # Connect to the robot server
    robot = FrankaRobotClient(server_addr="tcp://192.168.1.7:4242")

    for i in range(1000):
        width = robot.get_gripper_width()
        cprint(f"Current gripper width: {width:.4f} m", "cyan")
        time.sleep(0.05)
    


if __name__ == "__main__":
    main()

