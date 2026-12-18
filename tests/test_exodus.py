import pytest

import meshio

from . import helpers

netCDF4 = pytest.importorskip("netCDF4")

test_set = [
    helpers.empty_mesh,
    helpers.tri_mesh,
    helpers.tri_mesh_2d,
    helpers.triangle6_mesh,
    helpers.quad_mesh,
    helpers.quad8_mesh,
    helpers.tri_quad_mesh,
    helpers.tet_mesh,
    helpers.tet10_mesh,
    helpers.hex_mesh,
    helpers.hex20_mesh,
    helpers.add_point_data(helpers.tri_mesh, 1),
    helpers.add_point_data(helpers.tri_mesh, 2),
    helpers.add_point_data(helpers.tri_mesh, 3),
    helpers.add_point_sets(helpers.tri_mesh),
    helpers.add_point_sets(helpers.tet_mesh),
]


@pytest.mark.parametrize("mesh", test_set)
def test_io(mesh, tmp_path):
    helpers.write_read(tmp_path, meshio.exodus.write, meshio.exodus.read, mesh, 1.0e-15)


def test_hexa_elem_type(tmp_path):
    # #1516: Flow3D Cast writes elem_type "HEXA" for 8-node hexes
    import numpy as np

    path = tmp_path / "hexa.e"
    nc = netCDF4.Dataset(str(path), "w")
    nc.createDimension("len_string", 33)
    nc.createDimension("num_dim", 3)
    nc.createDimension("num_nodes", 8)
    nc.createDimension("num_elem", 1)
    nc.createDimension("num_el_blk", 1)
    nc.createDimension("num_nod_per_el1", 8)
    nc.createVariable("api_version", "f4")[:] = 4.0
    nc.createVariable("flt_params", "f4", ("len_string",))[:] = 0
    coord = nc.createVariable("coord", "f8", ("num_dim", "num_nodes"))
    coord[:] = [
        [0, 1, 0, 1, 0, 1, 0, 1],
        [0, 0, 1, 1, 0, 0, 1, 1],
        [0, 0, 0, 0, 1, 1, 1, 1],
    ]
    names = nc.createVariable("coor_names", "S1", ("num_dim", "len_string"))
    for i, ch in enumerate("XYZ"):
        names[i] = np.array(list(ch) + [""] * 32, dtype="S1")
    nc.createVariable("eb_prop1", "i4", ("num_el_blk",))[:] = [1]
    nc.createVariable("eb_status", "i4", ("num_el_blk",))[:] = [1]
    conn = nc.createVariable("connect1", "i4", ("num_elem", "num_nod_per_el1"))
    conn[:] = [[1, 2, 4, 3, 5, 6, 8, 7]]
    conn.elem_type = "HEXA"
    nc.close()

    mesh = meshio.read(path)
    assert len(mesh.cells) == 1
    assert mesh.cells[0].type == "hexahedron"


def test_generic_io(tmp_path):
    helpers.generic_io(tmp_path / "test.e")
    # With additional, insignificant suffix:
    helpers.generic_io(tmp_path / "test.0.e")
