import pytest

import meshio

from . import helpers

h5py = pytest.importorskip("h5py")


@pytest.mark.parametrize(
    "mesh",
    [
        helpers.empty_mesh,
        helpers.line_mesh,
        helpers.tri_mesh,
        helpers.tri_mesh_2d,
        helpers.tet_mesh,
    ],
)
def test_io(mesh, tmp_path):
    helpers.write_read(tmp_path, meshio.h5m.write, meshio.h5m.read, mesh, 1.0e-15)


def test_two_blocks_same_type(tmp_path):
    # https://github.com/nschloe/meshio/issues/1246
    # Readers like gmsh's produce one block per entity, so a mesh can hold
    # several blocks of the same type. h5m has one group per type.
    import numpy as np

    mesh = meshio.Mesh(
        np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 0, 0], [2, 1, 0]]),
        [
            ("triangle", [[0, 1, 2], [1, 3, 2]]),
            ("triangle", [[1, 4, 5], [1, 5, 3]]),
        ],
    )
    meshio.h5m.write(tmp_path / "test.h5m", mesh)
    out = meshio.h5m.read(tmp_path / "test.h5m")
    assert np.allclose(out.points, mesh.points)
    # The two blocks come back merged into one.
    assert len(out.cells) == 1
    assert np.array_equal(
        out.cells[0].data,
        np.array([[0, 1, 2], [1, 3, 2], [1, 4, 5], [1, 5, 3]]),
    )


def test_generic_io(tmp_path):
    helpers.generic_io(tmp_path / "test.h5m")
    # With additional, insignificant suffix:
    helpers.generic_io(tmp_path / "test.0.h5m")
