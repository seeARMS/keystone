"""Recording-clock freshness regressions for duplicate and resumed video PTS."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import test_aiport_flv_timing

from keystone import aiport_flv


def _relay_with_clock(monkeypatch, now):
    monkeypatch.setattr(aiport_flv, "time", SimpleNamespace(time=lambda: now[0], monotonic=lambda: now[0]))
    relay = test_aiport_flv_timing.make_relay()
    relay._stream_established = True
    relay.last_video_wall_clock_ms = 100_000
    return relay


@pytest.mark.parametrize("freeze_seconds", [5.0, 10.0, 30.0, 90.0])
def test_repeated_pts_never_regains_freshness_or_bumps_generation(monkeypatch, freeze_seconds):
    now = [100.0]
    relay = _relay_with_clock(monkeypatch, now)
    relay._record_video_timestamp(0, now[0])
    relay._record_video_timestamp(1000, now[0] + 1.0)
    generation = relay.media_generation
    last = 1000
    deadline = now[0] + 1.0 + freeze_seconds
    while now[0] < deadline:
        now[0] += 1.0
        relay._record_video_timestamp(last, now[0])
        if now[0] >= now[0]:  # deterministic duplicate frame, no sleep
            pass
    assert relay.fresh_video_clocks() is None
    assert relay.media_generation == generation


def test_duplicate_pts_after_freshness_expiry_does_not_reanchor(monkeypatch):
    now = [100.0]
    relay = _relay_with_clock(monkeypatch, now)
    relay._record_video_timestamp(0, now[0])
    relay._record_video_timestamp(1000, now[0] + 1.0)
    generation = relay.media_generation
    now[0] += 30.0
    assert relay.fresh_video_clocks() is None
    relay._record_video_timestamp(1000, now[0])
    assert relay.fresh_video_clocks() is None
    assert relay.media_generation == generation


def test_video_resume_after_duplicate_expiry_reestablishes_anchor(monkeypatch):
    now = [100.0]
    relay = _relay_with_clock(monkeypatch, now)
    relay._record_video_timestamp(0, now[0])
    relay._record_video_timestamp(1000, now[0] + 1.0)
    now[0] += 30.0
    relay._record_video_timestamp(1000, now[0])
    assert relay.fresh_video_clocks() is None
    generation = relay.media_generation
    now[0] += 1.0
    relay._record_video_timestamp(2000, now[0])
    assert relay.fresh_video_clocks() is not None
    assert relay.media_generation == generation + 1


def test_audio_progress_does_not_keep_video_anchor_fresh(monkeypatch):
    now = [100.0]
    relay = _relay_with_clock(monkeypatch, now)
    relay._record_video_timestamp(0, now[0])
    relay._record_video_timestamp(1000, now[0] + 1.0)
    # Audio timestamps are not recorded by _record_video_timestamp; advancing the
    # wall clock without a new video PTS must expire the video anchor.
    now[0] += 10.0
    assert relay.fresh_video_clocks() is None


def test_negative_or_large_pts_jump_keeps_generation_transition(monkeypatch):
    now = [100.0]
    relay = _relay_with_clock(monkeypatch, now)
    relay._record_video_timestamp(1000, now[0])
    generation = relay.media_generation
    relay._record_video_timestamp(500, now[0] + 0.1)
    assert relay.media_generation == generation + 1
    relay._record_video_timestamp(50_000, now[0] + 0.2)
    assert relay.media_generation == generation + 2


def test_low_rate_video_stays_anchor_fresh_until_cadence_limit(monkeypatch):
    now = [100.0]
    relay = _relay_with_clock(monkeypatch, now)
    relay._record_video_timestamp(0, now[0])
    relay._record_video_timestamp(4000, now[0] + 4.0)
    relay._record_video_timestamp(8000, now[0] + 8.0)
    assert relay.observed_video_fps == pytest.approx(0.25)
    assert relay.fresh_video_clocks() is not None


def test_first_pts_zero_is_a_valid_anchor(monkeypatch):
    now = [100.0]
    relay = _relay_with_clock(monkeypatch, now)
    relay._record_video_timestamp(0, now[0])
    assert list(relay._video_timestamps) == [0]
    assert relay.fresh_video_clocks() is not None
    assert relay.media_generation == 0


def test_short_duplicate_without_expiry_keeps_anchor(monkeypatch):
    now = [100.0]
    relay = _relay_with_clock(monkeypatch, now)
    relay._record_video_timestamp(1000, now[0])
    relay._record_video_timestamp(1000, now[0] + 0.2)
    assert list(relay._video_timestamps) == [1000]
    assert relay.fresh_video_clocks() is not None
