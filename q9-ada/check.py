"""Offline checks for the reported medians and the MMQ dispatch predicate."""
import json
from pathlib import Path
from statistics import median
import subprocess
import tempfile

root = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify():
    data = json.loads((root / "results.json").read_text())
    expected = {
        "A": [(4.488, 1826.2, 32.71), (28.099, 1166.4, 28.74)],
        "B": [(4.293, 1909.2, 32.81), (27.242, 1203.1, 28.69)],
        "Ubuntu": [(2.975, 2755.6, 36.98), (17.515, 1871.4, 31.33)],
    }
    for label, table in expected.items():
        samples = data[label]["samples"]
        repeats = 2 if label == "Ubuntu" else 3
        require([s["n"] for s in samples] == [8192, 32768] * repeats, label)
        for n, reference in zip((8192, 32768), table):
            group = [s for s in samples if s["n"] == n]
            require(all(r["cached"] == 0 and r["generated"] == 96 for r in group), label)
            values = tuple(round(median(r[k] for r in group), places)
                           for k, places in (("ttft_s", 3), ("pp", 1), ("tg", 2)))
            require(values == reference, (label, n, values))
            print(label, n, *values)
    for label in ("A", "B"):
        memory = data[label]["nvk_mib"]
        require([round(memory[n]["peak_mib"]) for n in ("8192", "32768")] == [8660, 12261], label)
        require(memory["after_termination"]["live_mib"] == 0, label)
    rows = data["mac_comparison"]
    require(sorted(r["n"] for r in rows) == [448, 1024, 2112, 8192, 32768], "inputs")
    require(sum(r["logits"] for r in rows) == 82193920, "logit count")
    require(all(r["max_abs"] == 0 and r["steps"] * 248320 == r["logits"]
                for r in rows), "logit summary")
    additions = "".join(line[1:] for line in (root / "driver.patch").read_text().splitlines(True)
                        if line.startswith("+"))
    require(additions.count((root / "guard.inc").read_text()) == 1, "guard differs from patch")
    with tempfile.TemporaryDirectory() as tmp:
        exe = str(Path(tmp) / "guard")
        subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-O2",
                        str(root / "test_guard.c"), "-o", exe], check=True)
        result = subprocess.check_output([exe], text=True).strip()
        require(result == "PASS 213 dispatch checks", result)
        print(result)


if __name__ == "__main__":
    verify()
