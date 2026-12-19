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


def test_multiple_blocks_same_type(tmp_path):
    # Two triangle blocks, as produced for meshes with physical groups (#1246).
    import numpy as np

    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
        ]
    )
    cells = [
        ("triangle", np.array([[0, 1, 2], [1, 3, 2]])),
        ("triangle", np.array([[1, 4, 3], [4, 5, 3]])),
    ]
    mesh = meshio.Mesh(points, cells)
    meshio.h5m.write(tmp_path / "test.h5m", mesh)
    out = meshio.h5m.read(tmp_path / "test.h5m")
    assert len(out.cells) == 1
    assert out.cells[0].type == "triangle"
    assert np.array_equal(
        out.cells[0].data, np.concatenate([c[1] for c in cells])
    )


def test_generic_io(tmp_path):
    helpers.generic_io(tmp_path / "test.h5m")
    # With additional, insignificant suffix:
    helpers.generic_io(tmp_path / "test.0.h5m")
