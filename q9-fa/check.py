"""Offline checks for the published FA256 sources and numeric summaries."""
from hashlib import sha256
from pathlib import Path
from statistics import median
import json
import math

ROOT = Path(__file__).resolve().parent


def require(ok, label):
    if not ok:
        raise ValueError(label)


def verify():
    hashes = {
        "fa.cu": "83ea2479fb2708ba1b1ed7eb34832de64fab2382c2a1d13f1e57536a47a65446",
        "fa.inc": "f847fbca31d897105394dc1a55756093f535bcbf0b186a9b7f8d0b0ee0b117c6",
    }
    for path, digest in hashes.items():
        require(sha256((ROOT / path).read_bytes()).hexdigest() == digest, path)
    data = json.loads((ROOT / "results.json").read_text())
    old = json.loads((ROOT.parent / "q9-ada/results.json").read_text())
    counts = {"mac_old": 3, "mac_recheck": 1, "mac_fa": 3, "ubuntu_old": 2, "ubuntu_fa": 3}
    metrics = data["metrics"]
    for n in ("8192", "32768"):
        for label, reps in counts.items():
            row = metrics[label][n]
            samples = row["samples"]
            require(len(samples) == reps, label)
            require(all(len(s) == 3 and all(math.isfinite(x) and x > 0 for x in s)
                        for s in samples), "sample")
            if label in ("mac_old", "ubuntu_old"):
                earlier = old["B" if label == "mac_old" else "Ubuntu"]["samples"]
                require(samples == [[r["ttft_s"], r["pp"], r["tg"]] for r in earlier
                                    if r["n"] == int(n)], "prior series")
            values = list(map(median, zip(*samples)))
            require(values == [row[k] for k in ("ttft", "pp", "tg")], "median")
            print(n, label, "%.3f %.1f %.2f" % tuple(values))
        a, b, u = (metrics[k][n] for k in ("mac_old", "mac_fa", "ubuntu_fa"))
        expected = dict(saved_s=a["ttft"] - b["ttft"], drop_pct=100*(1-b["ttft"]/a["ttft"]),
                        pp_gain_pct=100*(b["pp"]/a["pp"]-1), tg_gain_pct=100*(b["tg"]/a["tg"]-1),
                        pp_vs_ubuntu=100*b["pp"]/u["pp"], tg_vs_ubuntu=100*b["tg"]/u["tg"])
        for k, v in expected.items():
            require(math.isclose(v, data["comparison"][n][k], abs_tol=1e-10), k)
    peaks = data["peak_mib"]
    require([round(peaks[k][n]) for k in ("mac_old", "mac_fa") for n in ("8192", "32768")]
            == [8660, 12261, 7373, 7373], "NVK peaks")
    require(peaks["ubuntu_fa"] == 7514, "Ubuntu series peak")
    rows = data["accuracy"]
    require(sorted(r["n"] for r in rows) == [448, 1024, 2112, 8192, 32768], "inputs")
    require(sum(r["values"] for r in rows) == 82193920, "logits")
    for r in rows:
        require(r["steps"] * 248320 == r["values"], "vocabulary")
        require(r["hits"]/r["steps"] == r["top1"] and .95 <= r["top1"] <= 1, "top1")
        require(0 <= r["kl"] < .01 and 0 <= r["rmse"] <= r["absmax"], "logit metrics")
        if r["n"] > 1024:
            require(r["quality"] is True, "answer check")
    micro = data["micro"]
    require(len(micro) == 17 and sum(r["tests"] for r in micro) == 2219008, "coverage")
    require(all(0 <= r["max"] <= .004 and 0 <= r["rel"] <= .002 for r in micro), "tolerance")
    print("PASS FA256 summaries and source hashes")


if __name__ == "__main__":
    verify()
