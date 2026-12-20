"""The neutral default theme, overridden by an optional user theme outside the repo."""

from turntable2mesh.core import theme


def test_default_theme_has_all_tokens(tmp_path):
    t = theme.load_theme(user=tmp_path / "absent.toml")
    for mode in ("dark", "light"):
        assert {"bg", "surface", "text", "accent", "warm", "error"} <= set(t[mode])
    assert t["dark"]["bg"] == "#303030"  # Blender's default dark window background


def test_user_theme_overrides_some_values(tmp_path):
    u = tmp_path / "theme.toml"
    u.write_text('[dark]\naccent = "#123456"\n[fonts]\nui = "Some Font"\n')
    t = theme.load_theme(user=u)
    assert t["dark"]["accent"] == "#123456" and t["dark"]["bg"] == "#303030"
    assert t["fonts"]["ui"] == "Some Font" and t["fonts"]["mono"] == "DejaVu Sans Mono"
