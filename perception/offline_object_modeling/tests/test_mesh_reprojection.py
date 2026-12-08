import numpy as np

from perception.offline_object_modeling.mesh_reprojection import (
    camera_pose_in_mat,
    render_mesh_silhouette,
)
from perception.offline_object_modeling.mesh_utils import TriangleMesh


def test_camera_pose_in_mat_applies_similarity_to_translation_and_rotation():
    pose = np.eye(4)
    pose[:3, 3] = [1.0, 2.0, 3.0]
    rotation = np.asarray([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)

    transformed = camera_pose_in_mat(
        pose,
        scale=10.0,
        rotation=rotation,
        translation=np.asarray([5.0, 6.0, 7.0]),
    )

    assert np.allclose(transformed[:3, :3], rotation)
    assert np.allclose(transformed[:3, 3], [-15.0, 16.0, 37.0])


def test_render_mesh_silhouette_uses_realitykit_negative_z_forward_camera():
    mesh = TriangleMesh(
        vertices=np.asarray(
            [[-1.0, -1.0, -10.0], [1.0, -1.0, -10.0], [1.0, 1.0, -10.0], [-1.0, 1.0, -10.0]],
            dtype=np.float32,
        ),
        faces=np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
    )
    intrinsics = np.asarray([[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]])

    silhouette = render_mesh_silhouette(
        mesh,
        camera_to_mat=np.eye(4),
        intrinsics=intrinsics,
        image_shape=(100, 100),
    )

    assert silhouette[50, 50]
    assert silhouette.sum() > 300
    assert not silhouette[10, 10]
