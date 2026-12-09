"""DroneNation demo stack: Isaac Sim + Pegasus + PX4 SITL with a MAVLink GCS (web app) and a ROS 2
autonomy side whose modules can be switched at runtime. See docs/DEMO.md and docs/adr/0007-demo-stack.md.

Everything in this package except `sim_app` (Isaac Sim) and `ros_client` (rclpy) is pure Python and
unit-tested on a CPU machine without ROS, Isaac or PX4.
"""
