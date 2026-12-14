from engine import *
import time

if __name__ == "__main__":
    rows = []
    for seed in (7, 21, 42):
        p = cache / str(int(time.time() * 1000))
        p.mkdir()
        events = []
        run(
            dict(
                seed=seed,
                scenario="Class",
                tasks=5,
                samples=600,
                epochs=3,
                capacity=100,
            ),
            p,
            events.append,
        )
        (p / "results.json").write_text(
            json.dumps(dict(events=events, status="Complete", id=p.name))
        )
        for e in events:
            if "done" in e:
                v = e["metrics"]
                rows.append(
                    [
                        seed,
                        e["done"],
                        v["average"],
                        v["forgetting"],
                        v["bwt"],
                        v["seconds"],
                    ]
                )
                print(rows[-1])
    with (p / "seeds.csv").open("w", newline="") as f:
        csv.writer(f).writerows(
            [["seed", "method", "average", "forgetting", "bwt", "seconds"]] + rows
        )
