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


def test_write_non_tetra_raises(tmp_path):
    # #1012: non-tetra cells used to be dropped silently, leaving a file
    # with no element data at all.
    with pytest.raises(meshio.WriteError):
        meshio.cgns.write(tmp_path / "test.cgns", helpers.tri_mesh)


def test_write_mixed_raises(tmp_path):
    mesh = meshio.Mesh(
        helpers.tet_mesh.points, helpers.tet_mesh.cells + helpers.tri_mesh.cells
    )
    with pytest.raises(meshio.WriteError):
        meshio.cgns.write(tmp_path / "test.cgns", mesh)


def test_read_missing_element_data(tmp_path):
    # A file whose GridElements group has no data (as written before the
    # fix above) must fail with ReadError, not a raw KeyError.
    import h5py

    filepath = tmp_path / "test.cgns"
    with h5py.File(filepath, "w") as f:
        zone = f.create_group("Base").create_group("Zone1")
        coords = zone.create_group("GridCoordinates")
        for name in ("CoordinateX", "CoordinateY", "CoordinateZ"):
            coords.create_group(name).create_dataset(" data", data=[0.0])
        zone.create_group("GridElements").create_group("ElementRange")
    with pytest.raises(meshio.ReadError):
        meshio.cgns.read(filepath)
