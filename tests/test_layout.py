"""Window layout and HighGUI click mapping."""

import cv2

from dart_scorer.layout import compute_layout, image_point_from_window


def test_compute_layout_single_camera_places_board_beside_feed():
    layout = compute_layout((1920, 1080), dual=False, cam_size=(1280, 720))
    assert set(layout) == {"Dart Scorer", "Board"}
    cam_x, cam_y, cam_w, cam_h = layout["Dart Scorer"]
    board_x, board_y, board_w, board_h = layout["Board"]
    assert cam_x == 0 and cam_y == 0
    assert cam_w > 0 and cam_h > 0
    assert board_x >= cam_w
    assert board_w == board_h
    assert board_y == 0


def test_compute_layout_dual_stacks_second_camera():
    layout = compute_layout((1920, 1080), dual=True, cam_size=(1280, 720), cam2_size=(1280, 720))
    assert "Dart Scorer 2" in layout
    assert layout["Dart Scorer 2"][1] > layout["Dart Scorer"][1]


def test_compute_layout_debug_adds_mask_window():
    layout = compute_layout((1920, 1080), dual=False, debug=True)
    assert "Mask" in layout


def test_image_point_from_window_keeps_callback_image_coordinates(monkeypatch):
    """OpenCV already reports image pixels; scaling by the window rect would double-apply."""
    monkeypatch.setattr(cv2, "getWindowImageRect", lambda _win: (10, 20, 320, 180))
    assert image_point_from_window("Board", 640.0, 360.0, (1280, 720)) == (640.0, 360.0)
    assert image_point_from_window("Calibration", 12, 34, (1280, 720)) == (12.0, 34.0)
