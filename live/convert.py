"""Turn a growing live-timing recording into OpenF1-shaped JSON, continuously.

Runs with the openf1 checkout's virtualenv and source tree, so the records
come out of the same processing code that produced the REST data the models
were trained on:

    $env:PYTHONPATH = "..\\openf1\\src"
    ..\\openf1\\.venv\\Scripts\\python live\\convert.py RECORDING OUT_DIR SESSION_KEY [--once]

OUT_DIR gets <collection>/<session_key>.json for laps, pit, stints,
race_control, weather and drivers, rewritten atomically every few seconds,
plus _status.json with the time of the latest message.
"""

from __future__ import annotations

import ast
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from openf1.services.ingestor_livetiming.core.objects import Message
from openf1.services.ingestor_livetiming.core.processing.main import process_message

COLLECTIONS = ["laps", "pit", "stints", "race_control", "weather", "drivers"]
WRITE_EVERY_S = 5.0


def parse_line(line: str) -> Message | None:
    try:
        item = ast.literal_eval(line)
    except Exception:
        return None
    if not isinstance(item, (list, tuple)) or len(item) < 3:
        return None
    topic, content, ts = item[0], item[1], item[2]
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except ValueError:
            return None
    if not isinstance(content, dict) or not isinstance(topic, str):
        return None
    if not ts:
        return None
    t = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return Message(topic=topic.removesuffix(".z"), content=content, timepoint=t)


def _jsonable(doc) -> dict:
    out = {}
    for k, v in vars(doc).items():
        if k.startswith("_"):
            continue
        out[k] = v.isoformat() if isinstance(v, datetime) else v
    return out


def _write(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows), encoding="utf-8")
    # On Windows the swap fails while a reader has the file open; retry.
    for _ in range(50):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    os.replace(tmp, path)


class Converter:
    def __init__(self, out_dir: Path, session_key: int, meeting_key: int = 0):
        self.out = out_dir
        self.sk = session_key
        self.mk = meeting_key
        self.docs: dict[str, dict] = {c: {} for c in COLLECTIONS}
        self.n = 0
        self.last_t: datetime | None = None

    def feed(self, msg: Message) -> None:
        self.n += 1
        if self.last_t is None or msg.timepoint > self.last_t:
            self.last_t = msg.timepoint
        for name, docs in process_message(self.mk, self.sk, msg).items():
            if name in self.docs:
                for d in docs:
                    self.docs[name][d.unique_key] = d

    def write(self) -> None:
        for name, docs in self.docs.items():
            rows = [_jsonable(d) for d in sorted(docs.values())]
            _write(self.out / name / f"{self.sk}.json", rows)
        _write(
            self.out / "_status.json",
            {
                "messages": self.n,
                "last_message": self.last_t.isoformat() if self.last_t else None,
                "written_at": datetime.now(timezone.utc).isoformat(),
                "counts": {k: len(v) for k, v in self.docs.items()},
            },
        )


def run(recording: Path, out_dir: Path, session_key: int, once: bool) -> None:
    conv = Converter(out_dir, session_key)
    pos = 0
    buf = ""
    last_write = 0.0
    while True:
        if recording.exists():
            with recording.open("r", encoding="utf-8") as f:
                f.seek(pos)
                chunk = f.read()
                pos = f.tell()
            buf += chunk
            lines = buf.split("\n")
            buf = lines.pop()  # keep a half-written last line for next time
            for line in lines:
                msg = parse_line(line)
                if msg is not None:
                    conv.feed(msg)
        if once:
            if buf:
                msg = parse_line(buf)
                if msg is not None:
                    conv.feed(msg)
            conv.write()
            print(f"{conv.n} messages -> {out_dir}  {({k: len(v) for k, v in conv.docs.items()})}")
            return
        if time.time() - last_write >= WRITE_EVERY_S:
            conv.write()
            last_write = time.time()
        time.sleep(1.0)


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    run(Path(args[0]), Path(args[1]), int(args[2]), once="--once" in sys.argv)


if __name__ == "__main__":
    main()
