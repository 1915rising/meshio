import copy
import pathlib
from functools import partial

import numpy as np
import pytest

import meshio

from . import helpers


def gmsh_periodic():
    mesh = copy.deepcopy(helpers.quad_mesh)
    trns = [0] * 16  # just for io testing
    mesh.gmsh_periodic = [
        [0, (3, 1), None, [[2, 0]]],
        [0, (4, 6), None, [[3, 5]]],
        [1, (2, 1), trns, [[5, 0], [4, 1], [4, 2]]],
    ]
    return mesh


@pytest.mark.parametrize(
    "mesh",
    [
        # helpers.empty_mesh,
        helpers.line_mesh,
        helpers.tri_mesh,
        helpers.triangle6_mesh,
        helpers.quad_mesh,
        helpers.quad8_mesh,
        # helpers.tri_quad_mesh,
        helpers.tet_mesh,
        helpers.tet10_mesh,
        helpers.hex_mesh,
        helpers.hex20_mesh,
        helpers.add_point_data(helpers.tri_mesh, 1),
        helpers.add_point_data(helpers.tri_mesh, 3),
        helpers.add_point_data(helpers.tri_mesh, 9),
        helpers.add_cell_data(helpers.tri_mesh, [("a", (), np.float64)]),
        helpers.add_cell_data(helpers.tri_mesh, [("a", (3,), np.float64)]),
        helpers.add_cell_data(helpers.tri_mesh, [("a", (9,), np.float64)]),
        helpers.add_field_data(helpers.tri_mesh, [1, 2], int),
        helpers.add_field_data(helpers.tet_mesh, [1, 3], int),
        helpers.add_field_data(helpers.hex_mesh, [1, 3], int),
        gmsh_periodic(),
    ],
)
@pytest.mark.parametrize("binary", [False, True])
def test_gmsh22(mesh, binary, tmp_path):
    writer = partial(meshio.gmsh.write, fmt_version="2.2", binary=binary)
    helpers.write_read(tmp_path, writer, meshio.gmsh.read, mesh, 1.0e-15)


@pytest.mark.parametrize(
    "mesh",
    [
        helpers.tri_mesh,
        helpers.triangle6_mesh,
        helpers.quad_mesh,
        helpers.quad8_mesh,
        # helpers.tri_quad_mesh,
        helpers.tet_mesh,
        helpers.tet10_mesh,
        helpers.hex_mesh,
        helpers.hex20_mesh,
        helpers.add_point_data(helpers.tri_mesh, 1),
        helpers.add_point_data(helpers.tri_mesh, 3),
        helpers.add_point_data(helpers.tri_mesh, 9),
        helpers.add_cell_data(helpers.tri_mesh, [("a", (), np.float64)]),
        helpers.add_cell_data(helpers.tri_mesh, [("a", (3,), np.float64)]),
        helpers.add_cell_data(helpers.tri_mesh, [("a", (9,), np.float64)]),
        helpers.add_field_data(helpers.tri_mesh, [1, 2], int),
        helpers.add_field_data(helpers.tet_mesh, [1, 3], int),
        helpers.add_field_data(helpers.hex_mesh, [1, 3], int),
    ],
)
@pytest.mark.parametrize("binary", [False, True])
def test_gmsh40(mesh, binary, tmp_path):
    writer = partial(meshio.gmsh.write, fmt_version="4.0", binary=binary)

    helpers.write_read(tmp_path, writer, meshio.gmsh.read, mesh, 1.0e-15)


@pytest.mark.parametrize(
    "mesh",
    [
        helpers.tri_mesh,
        helpers.triangle6_mesh,
        helpers.quad_mesh,
        helpers.quad8_mesh,
        # helpers.tri_quad_mesh,
        helpers.tet_mesh,
        helpers.tet10_mesh,
        helpers.hex_mesh,
        helpers.hex20_mesh,
        helpers.add_point_data(helpers.tri_mesh, 1),
        helpers.add_point_data(helpers.tri_mesh, 3),
        helpers.add_point_data(helpers.tri_mesh, 9),
        helpers.add_cell_data(helpers.tri_mesh, [("a", (), np.float64)]),
        helpers.add_cell_data(helpers.tri_mesh, [("a", (3,), np.float64)]),
        helpers.add_cell_data(helpers.tri_mesh, [("a", (9,), np.float64)]),
        helpers.add_field_data(helpers.tri_mesh, [1, 2], int),
        helpers.add_field_data(helpers.tet_mesh, [1, 3], int),
        helpers.add_field_data(helpers.hex_mesh, [1, 3], int),
        gmsh_periodic(),
    ],
)
@pytest.mark.parametrize("binary", [False, True])
def test_gmsh41(mesh, binary, tmp_path):
    writer = partial(meshio.gmsh.write, fmt_version="4.1", binary=binary)
    helpers.write_read(tmp_path, writer, meshio.gmsh.read, mesh, 1.0e-15)


@pytest.mark.parametrize("binary", [False, True])
def test_gmsh42_entities(tmp_path, binary):
    # MSH 4.2 (Gmsh 5) adds an embedded-entity list after the bounding
    # entities of every curve, surface and volume in $Entities. Curve 4
    # below embeds point 2; the other lists are empty.
    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
    )
    filename = tmp_path / "square.msh"
    if binary:
        _write_msh42_binary(filename, points)
    else:
        filename.write_text(_MSH42_ASCII)
    mesh = meshio.read(filename)
    assert np.allclose(mesh.points, points)
    assert [c.data.tolist() for c in mesh.cells] == [[[0, 1, 2], [0, 2, 3]]]


_MSH42_ASCII = """$MeshFormat
4.2 0 8
$EndMeshFormat
$Entities
4 4 1 0
1 0 0 0 0
2 1 0 0 0
3 1 1 0 0
4 0 1 0 0
1 0 0 0 1 0 0 0 2 1 -2 0
2 1 0 0 1 1 0 0 2 2 -3 0
3 1 1 0 0 1 0 0 2 3 -4 0
4 0 1 0 0 0 0 0 2 4 -1 1 0 2
1 0 0 0 1 1 0 0 4 1 2 3 -4 0
$EndEntities
$Nodes
1 4 1 4
2 1 0 4
1
2
3
4
0 0 0
1 0 0
1 1 0
0 1 0
$EndNodes
$Elements
1 2 1 2
2 1 2 2
1 1 2 3
2 1 3 4
$EndElements
"""


def _write_msh42_binary(filename, points):
    import struct

    st, i32, f64 = np.dtype("u8"), np.dtype("i4"), np.dtype("f8")
    curves = [
        (1, (0, 0, 0, 1, 0, 0), (1, -2), ()),
        (2, (1, 0, 0, 1, 1, 0), (2, -3), ()),
        (3, (1, 1, 0, 0, 1, 0), (3, -4), ()),
        (4, (0, 1, 0, 0, 0, 0), (4, -1), ((0, 2),)),
    ]
    with open(filename, "wb") as fh:
        fh.write(b"$MeshFormat\n4.2 1 8\n")
        fh.write(struct.pack("i", 1) + b"\n")
        fh.write(b"$EndMeshFormat\n$Entities\n")
        np.array([4, 4, 1, 0], dtype=st).tofile(fh)
        for tag, xyz in enumerate(points, start=1):
            np.array([tag], dtype=i32).tofile(fh)
            np.array(xyz, dtype=f64).tofile(fh)
            np.array([0], dtype=st).tofile(fh)
        for tag, bbox, bounds, embedded in curves:
            np.array([tag], dtype=i32).tofile(fh)
            np.array(bbox, dtype=f64).tofile(fh)
            np.array([0], dtype=st).tofile(fh)
            np.array([len(bounds)], dtype=st).tofile(fh)
            np.array(bounds, dtype=i32).tofile(fh)
            np.array([len(embedded)], dtype=st).tofile(fh)
            for dim_tag in embedded:
                np.array(dim_tag, dtype=i32).tofile(fh)
        np.array([1], dtype=i32).tofile(fh)
        np.array((0, 0, 0, 1, 1, 0), dtype=f64).tofile(fh)
        np.array([0], dtype=st).tofile(fh)
        np.array([4], dtype=st).tofile(fh)
        np.array((1, 2, 3, -4), dtype=i32).tofile(fh)
        np.array([0], dtype=st).tofile(fh)
        fh.write(b"\n$EndEntities\n$Nodes\n")
        np.array([1, 4, 1, 4], dtype=st).tofile(fh)
        np.array([2, 1, 0], dtype=i32).tofile(fh)
        np.array([4], dtype=st).tofile(fh)
        np.array([1, 2, 3, 4], dtype=st).tofile(fh)
        points.astype(f64).tofile(fh)
        fh.write(b"\n$EndNodes\n$Elements\n")
        np.array([1, 2, 1, 2], dtype=st).tofile(fh)
        np.array([2, 1, 2], dtype=i32).tofile(fh)
        np.array([2], dtype=st).tofile(fh)
        np.array([[1, 1, 2, 3], [2, 1, 3, 4]], dtype=st).tofile(fh)
        fh.write(b"\n$EndElements\n")


def test_generic_io(tmp_path):
    helpers.generic_io(tmp_path / "test.msh")
    # With additional, insignificant suffix:
    helpers.generic_io(tmp_path / "test.0.msh")


@pytest.mark.parametrize(
    "filename, ref_sum, ref_num_cells",
    [("insulated-2.2.msh", 2.001762136876221, [21, 111])],
)
@pytest.mark.parametrize("binary", [False, True])
def test_reference_file(filename, ref_sum, ref_num_cells, binary, tmp_path):
    this_dir = pathlib.Path(__file__).resolve().parent
    filename = this_dir / "meshes" / "msh" / filename
    mesh = meshio.read(filename)
    tol = 1.0e-2
    s = mesh.points.sum()
    assert abs(s - ref_sum) < tol * ref_sum
    assert [c.type for c in mesh.cells] == ["line", "triangle"]
    assert [len(c.data) for c in mesh.cells] == ref_num_cells
    assert list(map(len, mesh.cell_data["gmsh:geometrical"])) == ref_num_cells
    assert list(map(len, mesh.cell_data["gmsh:physical"])) == ref_num_cells

    writer = partial(meshio.gmsh.write, fmt_version="2.2", binary=binary)
    helpers.write_read(tmp_path, writer, meshio.gmsh.read, mesh, 1.0e-15)


@pytest.mark.parametrize(
    "filename, ref_sum, ref_num_cells, ref_num_cells_in_cell_sets",
    [
        (
            "insulated-4.1.msh",
            2.001762136876221,
            {"line": 21, "triangle": 111},
            {"line": 27, "triangle": 120},
        )
    ],
    # Note that testing on number of cells in
    # cell_sets_dict will count both cells associated with physical tags, and
    # bounding entities.
)
@pytest.mark.parametrize("binary", [False, True])
def test_reference_file_with_entities(
    filename, ref_sum, ref_num_cells, ref_num_cells_in_cell_sets, binary, tmp_path
):
    this_dir = pathlib.Path(__file__).resolve().parent
    filename = this_dir / "meshes" / "msh" / filename

    mesh = meshio.read(filename)
    tol = 1.0e-2
    s = mesh.points.sum()
    assert abs(s - ref_sum) < tol * ref_sum
    assert {k: len(v) for k, v in mesh.cells_dict.items()} == ref_num_cells
    assert {
        k: len(v) for k, v in mesh.cell_data_dict["gmsh:physical"].items()
    } == ref_num_cells

    writer = partial(meshio.gmsh.write, fmt_version="4.1", binary=binary)

    num_cells = {k: 0 for k in ref_num_cells_in_cell_sets}
    for vv in mesh.cell_sets_dict.values():
        for k, v in vv.items():
            num_cells[k] += len(v)
    assert num_cells == ref_num_cells_in_cell_sets

    helpers.write_read(tmp_path, writer, meshio.gmsh.read, mesh, 1.0e-15)
