"""simulator bridges, urdf/sdf generators, autopilot exporters, and 3d fpv rendering."""

from kalma.sim.cpp_fcu import (
    CppFixedWingSession,
    CppQuadFCU,
    compile_cpp_fcu_library,
    load_cpp_fcu,
)
from kalma.sim.gazebo_bridge import (
    GazeboSITLLog,
    compose_gazebo_sitl_gif,
    is_gazebo_available,
    run_gazebo_sitl,
)
from kalma.sim.renderer import (
    export_interactive_html,
    render_fpv_simulator_frame,
    save_fpv_simulator_gif,
)
from kalma.sim.telemetry_io import (
    MAVLINK_CRC_EXTRA,
    export_flight_ulog,
    export_mavlink_tlog,
    export_point_cloud_ply,
    export_scene_obj,
    parse_mavlink_tlog,
)
from kalma.sim.theater_sdf import (
    build_multidomain_theater_sdf,
    launch_gazebo_world,
)
from kalma.sim.urdf_sdf import (
    GateSpec,
    ObstacleCylinder,
    build_gazebo_world_sdf,
    manipulator_to_urdf,
    motor_thrusts_to_speeds,
    quadrotor_to_sdf,
    quadrotor_to_urdf,
)

__all__ = [
    "CppFixedWingSession",
    "CppQuadFCU",
    "MAVLINK_CRC_EXTRA",
    "GateSpec",
    "GazeboSITLLog",
    "ObstacleCylinder",
    "build_gazebo_world_sdf",
    "build_multidomain_theater_sdf",
    "compile_cpp_fcu_library",
    "compose_gazebo_sitl_gif",
    "export_flight_ulog",
    "export_interactive_html",
    "export_mavlink_tlog",
    "export_point_cloud_ply",
    "export_scene_obj",
    "is_gazebo_available",
    "launch_gazebo_world",
    "load_cpp_fcu",
    "manipulator_to_urdf",
    "motor_thrusts_to_speeds",
    "parse_mavlink_tlog",
    "quadrotor_to_sdf",
    "quadrotor_to_urdf",
    "render_fpv_simulator_frame",
    "run_gazebo_sitl",
    "save_fpv_simulator_gif",
]
