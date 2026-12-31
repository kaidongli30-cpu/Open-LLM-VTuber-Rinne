"""Settings and fixed timings of the watch-together mode (MON-98).

``WatchSettings`` mirrors the ``watch_together`` block of ``conf.yaml``; the
defaults are the values written in the spec. The module constants are timings
the spec fixes without making them settings.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

PLAYER_POLL_SECONDS = 0.25
STATE_POLL_SECONDS = 1.0
# While a film plays, the pet is told this often not to nod off.
AWAKE_NOTICE_SECONDS = 30.0

# A line is sent when the playhead is this close to its release time.
RELEASE_LEAD_SECONDS = 0.15
# A reading this far from the expected position is a seek.
SEEK_TOLERANCE_SECONDS = 2.5
# Forward seeks this long drop every planned line; the seek chance needs it.
BIG_SEEK_SECONDS = 15.0
SEEK_SETTLE_SECONDS = 2.0
PAUSE_EVENT_SECONDS = 3.0
END_MARGIN_SECONDS = 5.0
CLOSED_END_SECONDS = 10.0
# The player names a file that is not there (moved, renamed): say so after this.
MISSING_FILE_NOTICE_SECONDS = 5.0
# Start and seek lines that cannot be said this soon are dropped.
EVENT_LINE_MAX_DELAY_SECONDS = 30.0
# No start chance when she spoke, or “陪看” was ticked, this recently.
START_EVENT_QUIET_SECONDS = 60.0

AFTER_CHAT_WAIT_SECONDS = 3.0
MANUAL_END_NO_TURN_SECONDS = 10.0
F8_MAX_WAIT_SECONDS = 120.0

PLAYBACK_TIMEOUT_EXTRA_SECONDS = 8.0
DUCK_RESTORE_EXTRA_SECONDS = 1.0

REFLEX_OFFSET_SECONDS = 0.3
REFLEX_HOLD_SECONDS = {1: 4.0, 2: 6.0, 3: 8.0}
REST_FACE_DELAY_SECONDS = 4.0
END_FACE_DELAY_SECONDS = 4.0
PERCEPTION_RETRY_MAX = 2
PERCEPTION_RETRY_GAP_SECONDS = 60.0
PERCEPTION_RETRY_MARGIN_SECONDS = 15.0
REFLEX_LINE_CLEARANCE_SECONDS = 6.0

# A session leaves a record in the chat history after this much playback.
MIN_WATCHED_FOR_RECORD_SECONDS = 60.0
# From then on the session record is rewritten this often while watching.
AUTOSAVE_SECONDS = 60.0
CHAT_RECENT_SECONDS = 180.0
SUMMARY_FALLBACK_SLICES = 10


def watch_enabled(agent_config: Any) -> bool:
    """The video-observation switch also enables the desktop watch menu."""
    return getattr(getattr(agent_config, "media_analysis", None), "enabled", False) is True


@dataclass(frozen=True)
class WatchSettings:
    segment_seconds: float = 45.0
    look_ahead_seconds: float = 240.0
    window_seconds: float = 90.0
    decision_lead_seconds: float = 90.0
    earliest_offset_seconds: float = 60.0
    budget_start: int = 1
    budget_refill_seconds: float = 720.0
    budget_max: int = 2
    decision_min_gap_seconds: float = 270.0
    min_gap_seconds: float = 75.0
    stale_drop_seconds: float = 5.0
    event_min_gap_seconds: float = 60.0
    duck_volume_ratio: float = 0.35
    reflex_min_gap_seconds: float = 8.0
    reflex_min_react: int = 1
    daily_cap_rmb: float = 30.0
    daily_cap_usd: float = 4.0
    brain_timeout_seconds: float = 80.0

    @classmethod
    def from_config(cls, config: Any) -> "WatchSettings":
        """Read a config object or dict; missing fields keep the defaults."""

        if config is None:
            return cls()
        values = {}
        for item in fields(cls):
            if isinstance(config, dict):
                value = config.get(item.name)
            else:
                value = getattr(config, item.name, None)
            if value is not None:
                values[item.name] = value
        return cls(**values)
