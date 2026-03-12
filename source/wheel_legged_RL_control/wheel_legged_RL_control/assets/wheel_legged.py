import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

import os
ASSET_DIR = os.path.abspath(os.path.dirname(__file__))

WHEEL_LEGGED_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/Collected_chassis.SLDASM/chassis.SLDASM.usd",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, 
            # fix_root_link=False,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.2),
        joint_pos={
            # "right_shoulder_pitch_joint": 0.35,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "active_legs": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_leg_0_joint",
                ".*_leg_1_joint",
            ],
            effort_limit_sim={
                ".*_leg_0_joint": 11.0, # 大腿 控制髋关节旋转
                ".*_leg_1_joint": 22.0, # 小腿 控制腿长
            },
            velocity_limit_sim={
                ".*_leg_0_joint": 43.96,
                ".*_leg_1_joint": 33.5,
            },
            stiffness={
                ".*_leg_0_joint": 50.0,
                ".*_leg_1_joint": 50.0,
            },
            damping={
                ".*_leg_0_joint": 1.0,
                ".*_leg_1_joint": 1.0,
            },
            armature={
                ".*_leg_.*_joint": 0.01,
            },
        ),
        "passive_legs": ImplicitActuatorCfg(
            joint_names_expr=[
                "(?!.*_leg_[01]_joint).*_leg_.*_joint"
            ],
            stiffness=0.0,
            damping=0.5,
            armature=0.01,
        ),
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_wheel_joint",
            ],
            effort_limit_sim={
                ".*_wheel_joint": 3.0,
            },
            velocity_limit_sim={
                ".*_wheel_joint": 60.0,
            },
            stiffness={
                ".*_wheel_joint": 40.0,
            },
            damping={
                ".*_wheel_joint": 1.0,
            },
            armature={
                ".*_wheel_joint": 0.01,
            },
        ),
    },
)
