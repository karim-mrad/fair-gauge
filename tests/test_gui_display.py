import pytest

from fair_gauge.gui.display import Display


@pytest.mark.parametrize(
    ("resolution", "dpi", "expected"),
    [
        ((1920, 1080), 96, 1),
        ((2560, 1440), 96, 4 / 3),
        ((2560, 1440), 144, 1.5),
        ((3840, 2160), 192, 2),
    ],
)
def test_display_scale_uses_resolution_and_os_dpi(resolution, dpi, expected):
    width, height = resolution
    display = Display((0, 0, width, height - 40), resolution, dpi)
    assert display.scale == pytest.approx(expected)


def test_smaller_work_area_keeps_room_for_the_compact_layout():
    display = Display((-1280, 0, 0, 760), (1280, 800), 192)
    assert display.scale < 2
    assert display.scale * 840 <= 1280
    assert display.scale * 590 <= 760
