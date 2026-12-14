from engine import *
import tempfile

if __name__ == "__main__":
    with (cache / "sensitivity.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["capacity", "order", "accuracy", "forgetting", "seconds"])
        for cap, order in [(k, "Original") for k in [0, 50, 100, 250, 500]] + [
            (100, "Reverse"),
            (100, "Shuffle"),
        ]:
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp)
                run(
                    dict(samples=600, algorithm="Replay", capacity=cap, order=order),
                    p,
                    lambda v: None,
                )
                v = json.loads((p / "metrics.json").read_text())["Replay"]
                w.writerow([cap, order, v["average"], v["forgetting"], v["seconds"]])
