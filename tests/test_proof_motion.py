"""How a page of papers scrolls: a spring after the wheel, and the edges under a dragged print."""

import pytest

from negpy.desktop.view.canvas.proof_motion import Spring, edge_speed


def test_the_spring_goes_no_further_than_the_page():
    spring = Spring()
    for distance in (60, 60, -60):
        spring.push(90, distance, 100)
    assert spring.target == 40


def test_the_spring_starts_at_rest_after_a_stop():
    spring = Spring()
    spring.push(0, 900, 1000)
    spring.step(16)
    spring.moving = False
    spring.push(500, 10, 1000)
    assert 500 <= spring.step(1) <= 501


def test_the_spring_takes_the_same_time_at_every_frame_rate():
    slow, fast = Spring(), Spring()
    for spring in (slow, fast):
        spring.push(0, 100, 1000)
    for _ in range(4):
        slow.step(16)
        fast.step(8), fast.step(8)
        assert slow.at == pytest.approx(fast.at)
    for _ in range(4):
        slow.step(16)
    assert slow.at >= 95


def test_a_page_scrolls_near_its_edges_alone():
    assert edge_speed(-1, 600) == edge_speed(601, 600) == edge_speed(300, 600) == 0
    assert edge_speed(0, 600) == -edge_speed(600, 600) < 0
