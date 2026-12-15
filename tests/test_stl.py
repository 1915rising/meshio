import pytest
from numpy.testing import assert_allclose

import meshio

from . import helpers


@pytest.mark.parametrize(
    "mesh",
    [helpers.empty_mesh, helpers.tri_mesh],
)
@pytest.mark.parametrize(
    "binary, tol",
    [
        (False, 1.0e-15),
        # binary STL only operates in single precision
        (True, 1.0e-8),
    ],
)
def test_stl(mesh, binary, tol, tmp_path):
    def writer(*args, **kwargs):
        return meshio.stl.write(*args, binary=binary, **kwargs)

    helpers.write_read(tmp_path, writer, meshio.stl.read, mesh, tol)


def test_stl_ascii_with_color_line(tmp_path):
    # Some exporters (e.g. BETA CAE ANSA) add color lines to ASCII STL
    # files; see #1355.
    filename = tmp_path / "colored.stl"
    filename.write_text(
        "solid colored\n"
        " color 0.9 0.1 0.1\n"
        " facet normal 0.0 0.0 1.0\n"
        "  outer loop\n"
        "   vertex 0.0 0.0 0.0\n"
        "   vertex 1.0 0.0 0.0\n"
        "   vertex 0.0 1.0 0.0\n"
        "  endloop\n"
        " endfacet\n"
        "endsolid colored\n"
    )
    mesh = meshio.stl.read(filename)
    assert_allclose(
        mesh.points,
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )
    assert mesh.cells[0].type == "triangle"
    assert mesh.cells[0].data.shape == (1, 3)
