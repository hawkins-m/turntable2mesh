"""renumber_images (colmap/register.py): image IDs in name order, whatever order COLMAP's
extractor threads finished in (thread order made solves unrepeatable)."""

from __future__ import annotations

import sqlite3

import pytest

from turntable2mesh.colmap.register import renumber_images

SCHEMA = """
CREATE TABLE frames (frame_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, rig_id INTEGER NOT NULL);
CREATE TABLE frame_data (frame_id INTEGER NOT NULL, data_id INTEGER NOT NULL,
                         sensor_id INTEGER NOT NULL, sensor_type INTEGER NOT NULL);
CREATE TABLE images (image_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, name TEXT NOT NULL UNIQUE,
                     camera_id INTEGER NOT NULL);
CREATE TABLE pose_priors (pose_prior_id INTEGER PRIMARY KEY NOT NULL, corr_data_id INTEGER NOT NULL,
                          corr_sensor_id INTEGER NOT NULL, corr_sensor_type INTEGER NOT NULL,
                          position BLOB, position_covariance BLOB, gravity BLOB,
                          coordinate_system INTEGER NOT NULL);
CREATE TABLE keypoints (image_id INTEGER PRIMARY KEY NOT NULL, rows INTEGER NOT NULL,
                        cols INTEGER NOT NULL, data BLOB);
CREATE TABLE descriptors (image_id INTEGER PRIMARY KEY NOT NULL, type INTEGER NOT NULL,
                          rows INTEGER NOT NULL, cols INTEGER NOT NULL, data BLOB);
CREATE TABLE matches (pair_id INTEGER PRIMARY KEY NOT NULL, rows INTEGER NOT NULL,
                      cols INTEGER NOT NULL, data BLOB);
CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY NOT NULL, rows INTEGER NOT NULL,
                                  cols INTEGER NOT NULL, data BLOB, config INTEGER NOT NULL,
                                  F BLOB, E BLOB, H BLOB, qvec BLOB, tvec BLOB);
"""


def make(path, order: list[str]):
    """Images written in `order` (as extractor threads might finish), with keypoint counts
    tied to the name so they can be followed through the renumbering."""
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    for k, n in enumerate(order, 1):
        con.execute("INSERT INTO images VALUES (?, ?, 1)", (k, n))
        con.execute("INSERT INTO frames VALUES (?, 1)", (k,))
        con.execute("INSERT INTO frame_data VALUES (?, ?, 1, 0)", (k, k))
        con.execute("INSERT INTO keypoints VALUES (?, ?, 6, ?)", (k, int(n[4:7]), n.encode()))
        con.execute("INSERT INTO descriptors VALUES (?, 0, 1, 128, ?)", (k, n.encode()))
    con.commit()
    return con


def state(con):
    q = {
        "images": "SELECT image_id, name FROM images ORDER BY image_id",
        "kp": "SELECT image_id, rows, data FROM keypoints ORDER BY image_id",
        "desc": "SELECT image_id, data FROM descriptors ORDER BY image_id",
        "frames": "SELECT frame_id, data_id FROM frame_data ORDER BY frame_id",
    }
    return {k: con.execute(v).fetchall() for k, v in q.items()}


def test_two_extraction_orders_end_with_the_same_ids(tmp_path):
    names = [f"IMG_{k:03d}.jpg" for k in range(1, 9)]
    a = make(tmp_path / "a.db", [names[i] for i in (3, 0, 7, 1, 5, 2, 6, 4)])
    b = make(tmp_path / "b.db", [names[i] for i in (6, 2, 0, 4, 7, 3, 1, 5)])
    a.close(), b.close()
    assert renumber_images(tmp_path / "a.db") > 0
    renumber_images(tmp_path / "b.db")
    sa = state(sqlite3.connect(tmp_path / "a.db"))
    assert sa == state(sqlite3.connect(tmp_path / "b.db"))
    assert sa["images"] == [(k, n) for k, n in enumerate(names, 1)]
    assert [r[2] for r in sa["kp"]] == [n.encode() for n in names]  # keypoints went along
    assert sa["frames"] == [(k, k) for k in range(1, 9)]
    assert renumber_images(tmp_path / "a.db") == 0  # already in order


def test_images_already_in_a_model_keep_their_ids(tmp_path):
    """Adding photos: the first 4 are in the model (and matched among themselves); only the
    images extracted after them are renumbered."""
    con = make(
        tmp_path / "db.db",
        [
            "IMG_004.jpg",
            "IMG_002.jpg",
            "IMG_003.jpg",
            "IMG_001.jpg",
            "IMG_008.jpg",
            "IMG_006.jpg",
            "IMG_005.jpg",
            "IMG_007.jpg",
        ],
    )
    con.execute("INSERT INTO matches VALUES (?, 1, 2, NULL)", (1 * 2147483647 + 2,))
    con.commit()
    con.close()
    renumber_images(tmp_path / "db.db", after=4)
    s = state(sqlite3.connect(tmp_path / "db.db"))
    assert s["images"][:4] == [
        (1, "IMG_004.jpg"),
        (2, "IMG_002.jpg"),
        (3, "IMG_003.jpg"),
        (4, "IMG_001.jpg"),
    ]
    assert s["images"][4:] == [
        (5, "IMG_005.jpg"),
        (6, "IMG_006.jpg"),
        (7, "IMG_007.jpg"),
        (8, "IMG_008.jpg"),
    ]


def test_it_refuses_once_the_new_images_are_matched(tmp_path):
    con = make(tmp_path / "db.db", ["IMG_002.jpg", "IMG_001.jpg"])
    con.execute("INSERT INTO matches VALUES (?, 1, 2, NULL)", (1 * 2147483647 + 2,))
    con.commit()
    con.close()
    with pytest.raises(RuntimeError, match="already in matches"):
        renumber_images(tmp_path / "db.db")
