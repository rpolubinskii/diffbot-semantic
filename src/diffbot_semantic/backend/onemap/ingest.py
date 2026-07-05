"""ROS ingestion for the OneMap backend: /semantic/* compressed RGB-D + map-frame odom.

The decode/pose helpers are plain functions (no rclpy) so they stay unit-testable in a
GPU-less, ROS-less environment; only ``OneMapIngestNode`` needs a sourced ROS 2.
"""

from __future__ import annotations

import threading

import numpy as np

# Rotation from the x-forward/y-left/z-up camera frame OneMap projects with into the
# ROS optical frame (z-forward/x-right/y-down) our odom poses are expressed in.
# Columns are the optical-frame coordinates of the x-forward frame's basis vectors.
OPTICAL_FROM_XFWD = np.array(
    [
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)


def quaternion_to_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    norm = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm == 0:
        raise ValueError("zero-norm quaternion")
    qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def pose_matrix_from_odom(
    position: tuple[float, float, float],
    orientation_xyzw: tuple[float, float, float, float],
) -> np.ndarray:
    """map→optical pose (as carried on /semantic/odom) → map→x-forward-camera 4x4.

    OneMap's projection extracts yaw only and assumes the camera x-axis points
    forward, so the optical-frame pose must be re-expressed before update().
    """
    t_map_optical = np.eye(4)
    t_map_optical[:3, :3] = quaternion_to_matrix(*orientation_xyzw)
    t_map_optical[:3, 3] = position
    t_map_xfwd = t_map_optical.copy()
    t_map_xfwd[:3, :3] = t_map_optical[:3, :3] @ OPTICAL_FROM_XFWD
    return t_map_xfwd


def decode_rgb(data: bytes) -> np.ndarray:
    """JPEG/PNG CompressedImage payload → RGB uint8 (H, W, 3)."""
    import cv2

    image = cv2.imdecode(np.frombuffer(bytes(data), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("failed to decode compressed color image")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def decode_compressed_depth(data: bytes, depth_scale: float = 1000.0) -> np.ndarray:
    """compressedDepth payload (12-byte header + PNG uint16 mm) → float32 metres (H, W)."""
    import cv2

    depth = cv2.imdecode(np.frombuffer(bytes(data)[12:], np.uint8), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise ValueError("failed to decode compressedDepth image")
    return depth.astype(np.float32) / depth_scale


def intrinsics_from_camera_info(k: "list[float] | np.ndarray") -> np.ndarray:
    matrix = np.asarray(k, dtype=np.float64).reshape(3, 3)
    if matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
        raise ValueError(f"camera_info carries no focal length: {matrix}")
    return matrix


class OneMapIngestNode:
    """rclpy node syncing the /semantic/* export bundle into a latest-wins slot.

    The export node stamps color/depth/odom identically per keyframe, so an exact
    TimeSynchronizer applies. Frames are shed, not queued: the mapping worker always
    sees the newest bundle.
    """

    def __init__(self, topic_prefix: str) -> None:
        import rclpy.node
        from message_filters import Subscriber, TimeSynchronizer
        from nav_msgs.msg import Odometry
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, CompressedImage

        self._node = rclpy.node.Node("diffbot_semantic_onemap")
        self._lock = threading.Lock()
        self._latest: tuple | None = None
        self._available = threading.Event()
        self._camera_matrix: np.ndarray | None = None
        self.last_frame_time: float | None = None
        self.frames_received = 0

        prefix = topic_prefix.rstrip("/")
        color_sub = Subscriber(
            self._node, CompressedImage, f"{prefix}/color/image_raw/compressed",
            qos_profile=qos_profile_sensor_data,
        )
        depth_sub = Subscriber(
            self._node, CompressedImage, f"{prefix}/aligned_depth/image_raw/compressedDepth",
            qos_profile=qos_profile_sensor_data,
        )
        odom_sub = Subscriber(self._node, Odometry, f"{prefix}/odom")
        self._sync = TimeSynchronizer([color_sub, depth_sub, odom_sub], queue_size=10)
        self._sync.registerCallback(self._on_synced)
        self._camera_info_sub = self._node.create_subscription(
            CameraInfo, f"{prefix}/color/camera_info", self._on_camera_info,
            qos_profile_sensor_data,
        )

    @property
    def node(self):
        return self._node

    @property
    def camera_matrix(self) -> np.ndarray | None:
        return self._camera_matrix

    def _on_camera_info(self, msg) -> None:
        if self._camera_matrix is None:
            self._camera_matrix = intrinsics_from_camera_info(msg.k)

    def _on_synced(self, color_msg, depth_msg, odom_msg) -> None:
        import time

        with self._lock:
            self._latest = (color_msg, depth_msg, odom_msg)
            self.last_frame_time = time.time()
            self.frames_received += 1
        self._available.set()

    def take_frame(self, timeout: float) -> tuple | None:
        """Newest unprocessed (rgb HWC uint8, depth_m float32 HW, T_map_xfwd 4x4) or None."""
        if not self._available.wait(timeout):
            return None
        with self._lock:
            item = self._latest
            self._latest = None
            self._available.clear()
        if item is None:
            return None
        color_msg, depth_msg, odom_msg = item
        rgb = decode_rgb(color_msg.data)
        depth = decode_compressed_depth(depth_msg.data)
        pose = odom_msg.pose.pose
        transform = pose_matrix_from_odom(
            (pose.position.x, pose.position.y, pose.position.z),
            (pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w),
        )
        return rgb, depth, transform

    def destroy(self) -> None:
        self._node.destroy_node()
