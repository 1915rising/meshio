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


def test_truss_block(tmp_path):
    # #1436: a TRUSS block (1D, 2 nodes) next to a tetra block
    import numpy as np

    path = tmp_path / "truss.e"
    nc = netCDF4.Dataset(str(path), "w")
    nc.createDimension("len_string", 33)
    nc.createDimension("num_dim", 3)
    nc.createDimension("num_nodes", 5)
    nc.createDimension("num_elem", 2)
    nc.createDimension("num_el_blk", 2)
    nc.createDimension("num_el_in_blk1", 1)
    nc.createDimension("num_nod_per_el1", 4)
    nc.createDimension("num_el_in_blk2", 1)
    nc.createDimension("num_nod_per_el2", 2)
    nc.createDimension("num_qa_rec", 0)
    nc.createDimension("num_info", 0)
    nc.createDimension("time_step", 0)
    nc.createVariable("api_version", "f4")[:] = 4.0
    nc.createVariable("flt_params", "f4", ("len_string",))[:] = 0
    nc.createVariable("title", "S1", ("len_string",))[:] = np.array(
        list("t") + [""] * 32, dtype="S1"
    )
    coord = nc.createVariable("coord", "f8", ("num_dim", "num_nodes"))
    coord[:] = [[0, 1, 0, 0, 2], [0, 0, 1, 0, 2], [0, 0, 0, 1, 2]]
    names = nc.createVariable("coor_names", "S1", ("num_dim", "len_string"))
    for i, ch in enumerate("XYZ"):
        names[i] = np.array(list(ch) + [""] * 32, dtype="S1")
    nc.createVariable("eb_prop1", "i4", ("num_el_blk",))[:] = [1, 2]
    nc.createVariable("eb_status", "i4", ("num_el_blk",))[:] = [1, 1]
    c1 = nc.createVariable("connect1", "i4", ("num_el_in_blk1", "num_nod_per_el1"))
    c1[:] = [[1, 2, 3, 4]]
    c1.elem_type = "TETRA"
    c2 = nc.createVariable("connect2", "i4", ("num_el_in_blk2", "num_nod_per_el2"))
    c2[:] = [[1, 5]]
    c2.elem_type = "TRUSS"
    nc.close()

    mesh = meshio.read(path)
    assert [c.type for c in mesh.cells] == ["tetra", "line"]
    assert mesh.cells[1].data.tolist() == [[0, 4]]


def test_generic_io(tmp_path):
    helpers.generic_io(tmp_path / "test.e")
    # With additional, insignificant suffix:
    helpers.generic_io(tmp_path / "test.0.e")
