"""Rename plan #9: new COLMAP exports say "turntable2mesh <version>" (readers accept both)."""

from turntable2mesh import __version__


def test_software_value_uses_the_new_name():
    import inspect

    from turntable2mesh.exporters import colmap

    assert 'f"turntable2mesh {__version__}"' in inspect.getsource(colmap)
    assert __version__
