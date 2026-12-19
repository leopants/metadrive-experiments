"""The driving environment: scenario seeds, MetaDrive configuration, and the student's camera and lidar."""
import numpy as np
from metadrive import MetaDriveEnv
from metadrive.component.sensors.point_cloud_lidar import PointCloudLidar
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.policy.idm_policy import IDMPolicy

# Each seed is one procedurally generated map with traffic. The three sets are disjoint.
EVAL_SEEDS = range(0, 1000)
VAL_SEEDS = range(4000, 4500)  # checkpoint selection
TRAIN_SEEDS = range(5000, 10000)

# The observation the bundled PPO expert was trained with: the car's own state, the route, the true position and
# speed of the four nearest vehicles, and 240 ray-cast lidar distances.
EXPERT_SENSORS = dict(
    lidar=dict(num_lasers=240, distance=50, num_others=4, gaussian_noise=0.0, dropout_prob=0.0),
    side_detector=dict(num_lasers=0, distance=50, gaussian_noise=0.0, dropout_prob=0.0),
    lane_line_detector=dict(num_lasers=0, distance=20, gaussian_noise=0.0, dropout_prob=0.0),
)

# The student's lidar is four 90-degree views tiled into a panorama. MetaDrive turns depth into points with one focal
# length for both axes, which is only correct for square pixels, so the vertical field of view follows from the size.
VIEW_W, VIEW_H = 64, 16
VIEW_FOV = (90.0, float(np.degrees(2 * np.arctan(VIEW_H / VIEW_W))))
VIEW_HEADINGS = (0, 90, 180, 270)
LIDAR_HEIGHT, LIDAR_PITCH, LIDAR_RANGE = 1.8, -10.0, 50.0  # metres, degrees, metres

RGB_SHAPE = (3, 96, 96)
LIDAR_SHAPE = (2, VIEW_H, VIEW_W * len(VIEW_HEADINGS))  # channels: range, height above ground
EGO_DIM = 19  # 9 values on the car's own state, 10 on the route; nothing about other vehicles


def make_env(sensors=False, idm=False):
    """A headless environment. `sensors` adds camera and lidar; `idm` lets the rule-based driver control the car."""
    config = dict(
        start_seed=0,
        num_scenarios=TRAIN_SEEDS.stop,
        map=3,  # road blocks per map
        traffic_density=0.1,
        random_agent_model=False,
        vehicle_config=dict(EXPERT_SENSORS),
        store_map=False,  # thousands of cached maps would exhaust memory
        log_level=50,
    )
    if idm:
        config["agent_policy"] = IDMPolicy
    if sensors:
        config.update(
            image_observation=True,
            norm_pixel=False,
            stack_size=1,
            # Not named "lidar": that is the ray-cast lidar the expert uses.
            sensors=dict(rgb_camera=(RGBCamera, *RGB_SHAPE[1:]), point_lidar=(PointCloudLidar, VIEW_W, VIEW_H, True)),
            show_interface=False,
            show_logo=False,
            show_fps=False,
        )
        config["vehicle_config"].update(
            image_source="rgb_camera",
            # These markers would be drawn into the camera image and show the student its route.
            show_navi_mark=False,
            show_dest_mark=False,
            show_line_to_dest=False,
            show_line_to_navi_mark=False,
            show_navigation_arrow=False,
        )
    env = MetaDriveEnv(config)
    if sensors:
        env.reset(seed=TRAIN_SEEDS.start)
        env.engine.get_sensor("point_lidar").lens.setFov(*VIEW_FOV)
    return env


def expert_obs(obs):
    """The expert's input. It was trained under an older convention in which two features had the opposite sign."""
    obs = np.array(obs, dtype=np.float32)
    obs[[10, 15]] = 1 - obs[[10, 15]]
    return obs


def capture(env, obs):
    """The student's input: (RGB image uint8, lidar panorama float16, ego and route vector float32)."""
    rgb = obs["image"][..., -1][..., ::-1].transpose(2, 0, 1)  # BGR, HWC -> RGB, CHW
    lidar = env.engine.get_sensor("point_lidar")
    views = [lidar.perceive(True, env.agent.origin, [0, 0, LIDAR_HEIGHT], [h, LIDAR_PITCH, 0]) for h in VIEW_HEADINGS]
    points = np.concatenate(views, axis=1)[::-1]  # top beam first
    distance = np.linalg.norm(points, axis=-1)
    height = np.clip((points[..., 2] + LIDAR_HEIGHT) / 3.0, -1.0, 2.0)
    panorama = np.where(distance < LIDAR_RANGE, [distance / LIDAR_RANGE, height], 0.0)  # zero where nothing is hit
    return rgb.copy(), panorama.astype(np.float16), np.asarray(obs["state"][:EGO_DIM], dtype=np.float32)
