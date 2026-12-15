import json
import time

from common import CACHE, OUT, DR, load_stream, _js, MODELS, MS
from decide import Flex


def norm(ev):
    return [json.dumps(e, sort_keys=True, default=_js) for e in ev]


def main():
    sensors = MS.load(MODELS / "monitor_v1")["decider"].sensors
    flex = Flex(sensors)
    out = dict(streams=0, identical=0, mismatches=[], R={})
    for half in ("A", "B"):
        cal = [load_stream(CACHE / "cal" / half / f"seed{s}") for s in DR.CAL_SEEDS]
        out["R"][half] = flex.calibrate_R(cal)
    t = time.perf_counter()
    for path in sorted((CACHE / "main").glob("*/*.npz")):
        c = load_stream(path.with_suffix(""))
        new = norm(flex.events(c, c["R"]))
        old = norm(c["events"])
        out["streams"] += 1
        if new == old:
            out["identical"] += 1
        else:
            out["mismatches"].append(dict(stream=str(path.relative_to(CACHE)), saved=len(old), new=len(new),
                                          first=next((i for i, (a, b) in enumerate(zip(old, new)) if a != b), None)))
    out["seconds_per_stream"] = (time.perf_counter() - t) / max(out["streams"], 1)
    (OUT / "flex_verification.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "mismatches"}), len(out["mismatches"]))


if __name__ == "__main__":
    main()
