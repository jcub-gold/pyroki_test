import time
import types

import numpy as np
import pyroki as pk
import viser
from viser.extras import ViserUrdf
from yourdfpy import URDF

import pyroki_snippets as pks


def _ensure_joint_velocity_limits(urdf: URDF, default_velocity: float) -> None:
    """Add in-memory velocity limits so PyRoKi can parse URDFs that omit them."""
    joints = getattr(urdf, "joints", None)
    if joints is None:
        joint_map = getattr(urdf, "joint_map", None)
        if isinstance(joint_map, dict):
            joints = joint_map.values()
    if joints is None:
        robot = getattr(urdf, "robot", None)
        if robot is not None:
            joints = getattr(robot, "joints", None)
            if joints is None:
                joint_map = getattr(robot, "joint_map", None)
                if isinstance(joint_map, dict):
                    joints = joint_map.values()
    if joints is None:
        raise AttributeError("Unable to find joints on URDF object.")

    for joint in joints:
        if joint.type == "fixed":
            continue
        limit = getattr(joint, "limit", None)
        if limit is None:
            joint.limit = types.SimpleNamespace(
                lower=None,
                upper=None,
                velocity=default_velocity,
                effort=None,
            )
        elif getattr(limit, "velocity", None) is None:
            limit.velocity = default_velocity


def main():
    """Main function for basic IK."""

    urdf = URDF.load(
        "/store/real/jngoldbe/real2code2real/pyroki_test/assets/rby1m/model.urdf"
    )
    _ensure_joint_velocity_limits(urdf, default_velocity=1e6)
    target_link_name = "ee_right"

    # Create robot.
    robot = pk.Robot.from_urdf(urdf)

    # Set up visualizer.
    server = viser.ViserServer(port=8090)
    server.scene.add_grid("/ground", width=2, height=2)
    base_frame = server.scene.add_frame("/base", show_axes=False)
    urdf_vis = ViserUrdf(server, urdf, root_node_name="/base")

    # Create interactive controller with initial position.
    ik_target = server.scene.add_transform_controls(
        "/ik_target", scale=0.2, position=(0.6, 0.0, 0.6), wxyz=(1, 0, 0, 0)
    )
    timing_handle = server.gui.add_number("Elapsed (ms)", 0.001, disabled=True)
    cfg = np.array(robot.joint_var_cls(0).default_factory())

    while True:
        # Solve IK.
        start_time = time.time()
        base_pos, base_wxyz, cfg = pks.solve_ik_with_base(
            robot=robot,
            target_link_name=target_link_name,
            target_position=np.array(ik_target.position),
            target_wxyz=np.array(ik_target.wxyz),
            fix_base_position=(False, False, True),
            fix_base_orientation=(True, True, False),
            prev_pos=base_frame.position,
            prev_wxyz=base_frame.wxyz,
            prev_cfg=cfg,
        )

        # Update timing handle.
        elapsed_time = time.time() - start_time
        timing_handle.value = 0.99 * timing_handle.value + 0.01 * (elapsed_time * 1000)

        # Update visualizer.
        urdf_vis.update_cfg(cfg)
        base_frame.position = np.array(base_pos)
        base_frame.wxyz = np.array(base_wxyz)


if __name__ == "__main__":
    main()
