import numpy as np
import pytest

import meshio

from . import helpers


@pytest.mark.parametrize(
    "mesh",
    [
        # helpers.empty_mesh,
        helpers.tet_mesh
    ],
)
def test(mesh, tmp_path):
    helpers.write_read(tmp_path, meshio.cgns.write, meshio.cgns.read, mesh, 1.0e-15)


def test_2d_points(tmp_path):
    # 2D points are padded with a 0 third component, like in the other
    # writers that require 3D points (e.g. VTK).
    mesh = meshio.Mesh(
        np.array(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]]
        ),
        [("tetra", np.array([[0, 1, 2, 4]]))],
    )
    filepath = tmp_path / "mesh.cgns"
    meshio.cgns.write(filepath, mesh)
    out = meshio.cgns.read(filepath)
    assert out.points.shape == (5, 3)
    assert np.allclose(out.points[:, :2], mesh.points)
    assert np.allclose(out.points[:, 2], 0.0)
