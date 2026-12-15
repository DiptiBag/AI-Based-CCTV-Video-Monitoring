from datetime import datetime

from app.video import reader


def test_half_width_dvr_frames_are_restored_to_natural_proportions(monkeypatch):
    monkeypatch.setattr(reader.settings, "video_display_aspect", "auto")
    assert reader.display_size(960, 1080) == (1920, 1080)
    assert reader.display_size(1920, 1080) is None
    assert reader.display_size(848, 478) is None
    assert reader.display_size(720, 576, sample_aspect=16 / 15) == (768, 576)


def test_display_aspect_can_be_forced_or_disabled(monkeypatch):
    monkeypatch.setattr(reader.settings, "video_display_aspect", "off")
    assert reader.display_size(960, 1080) is None
    monkeypatch.setattr(reader.settings, "video_display_aspect", "4:3")
    assert reader.display_size(960, 1080) == (1440, 1080)


def test_dvr_container_start_epoch_is_recording_wall_clock():
    probe = "  Duration: 01:00:00.04, start: 1796468400.000000, bitrate: 1024 kb/s"
    assert reader._dvr_start_time(probe) == datetime(2026, 12, 5, 11, 0, 0)
    assert reader._dvr_start_time("  Duration: 00:05:00.00, start: 0.000000, bitrate: 900 kb/s") is None
