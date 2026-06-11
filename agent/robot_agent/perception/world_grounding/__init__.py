"""World grounding package for the embodied education robot."""

from .detectors import ColorPatchDetector, ExternalObjectDetector, MockDetectionSpec, MockObjectDetector
from .grounding import WorldGrounding, WorldGroundingConfig
from .pose_estimators import CentroidPoseEstimator, ExternalPoseEstimator, FoundationPoseEstimator
from .foundationpose_backend import FoundationPoseBackend, FoundationPoseConfig
from .foundationpose_client import (
    FoundationPoseServiceClient,
    FoundationPoseServiceConfig,
    FoundationPoseServiceGroundingAdapter,
)
from .object_registry import ObjectRegistry, RegisteredObject
from robot_agent.perception.operation_parameter_planner import OperationParameterPlanner
from .rgbd_subscriber import RGBDSubscriber, RGBDSubscriberConfig
from .rgbd_payload import array_to_payload, camera_info_to_payload, rgbd_frame_to_payload
from .safety import SafetyChecker, WorkspaceBounds, default_education_workspace
from .schemas import (
    BoundingBox2D,
    BoundingBox3D,
    CameraInfo,
    Detection,
    ObjectInstance,
    ObjectTemplate,
    Pose,
    Quaternion,
    RGBDFrame,
    SafetyState,
    SpatialRelation,
    Vector3,
    WorldState,
)
from .tf_utils import IdentityTransformer, RosTfTransformer, StaticFrameTransformer, Transform
from .adapter import AgentWorldGroundingAdapter, object_instance_to_world_object, world_state_to_objects

__all__ = [
    "BoundingBox2D",
    "BoundingBox3D",
    "AgentWorldGroundingAdapter",
    "CameraInfo",
    "CentroidPoseEstimator",
    "ColorPatchDetector",
    "Detection",
    "ExternalObjectDetector",
    "ExternalPoseEstimator",
    "FoundationPoseEstimator",
    "FoundationPoseBackend",
    "FoundationPoseConfig",
    "FoundationPoseServiceClient",
    "FoundationPoseServiceConfig",
    "FoundationPoseServiceGroundingAdapter",
    "ObjectRegistry",
    "OperationParameterPlanner",
    "RegisteredObject",
    "RGBDSubscriber",
    "RGBDSubscriberConfig",
    "array_to_payload",
    "camera_info_to_payload",
    "rgbd_frame_to_payload",
    "IdentityTransformer",
    "MockDetectionSpec",
    "MockObjectDetector",
    "ObjectInstance",
    "ObjectTemplate",
    "Pose",
    "Quaternion",
    "RGBDFrame",
    "RosTfTransformer",
    "SafetyChecker",
    "SafetyState",
    "SpatialRelation",
    "StaticFrameTransformer",
    "Transform",
    "Vector3",
    "WorkspaceBounds",
    "WorldGrounding",
    "WorldGroundingConfig",
    "WorldState",
    "object_instance_to_world_object",
    "world_state_to_objects",
    "default_education_workspace",
]
