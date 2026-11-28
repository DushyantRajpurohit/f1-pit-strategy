"""Record the F1 live timing feed without an F1 TV account.

Runs with the openf1 checkout's virtualenv (it has fastf1_livetiming):

    ..\\openf1\\.venv\\Scripts\\python live\\record.py live\\recordings\\race.txt

Why not `python -m fastf1_livetiming save`:
- the old SignalR endpoint now answers 401 without a login, and the CLI only
  reaches the SignalR Core endpoint through --auth, which demands F1_TOKEN;
  SignalR Core itself accepts no_auth=True;
- the client drops everything in the first 5 s after connecting, which is
  where the reply to Subscribe lands: the full starting state (driver list,
  session info, current tyres). Without it, a recording that starts mid-
  session can't be parsed.

Each line is a Python literal list [topic, data, timestamp]. Starting-state
lines carry the time they were received and "initial": True.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone

from fastf1_livetiming.signalrcore.client import SignalRCoreClient

TOPICS = [
    "Heartbeat",
    "SessionInfo",
    "SessionData",
    "SessionStatus",
    "TrackStatus",
    "LapCount",
    "ExtrapolatedClock",
    "DriverList",
    "TimingData",
    "TimingAppData",
    "TimingStats",
    "RaceControlMessages",
    "WeatherData",
    "PitLaneTimeCollection",
    "PitStopSeries",
    "PitStop",
]


class Recorder(SignalRCoreClient):
    def _on_message(self, msg):
        result = getattr(msg, "result", None)
        if isinstance(result, dict):
            now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            lines = [str([topic, value, now, True]) for topic, value in result.items()]
            self._t_last_message = time.time()
            self._has_received_message = True
            self._output_file.write("\n".join(lines) + "\n")
            self._output_file.flush()
            return
        super()._on_message(msg)


def main() -> None:
    out = sys.argv[1]
    timeout = int(sys.argv[2]) if len(sys.argv) > 2 else 3600
    Recorder(out, TOPICS, filemode="a", timeout=timeout, no_auth=True).start()


if __name__ == "__main__":
    main()
