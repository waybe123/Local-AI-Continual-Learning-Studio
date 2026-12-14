from engine import *
from safetensors.torch import load_file
import tempfile


def test():
    m = metrics([[0.7], [0.9, 0.6], [0.5, 0.4, 0.9]])
    assert np.allclose([m["average"], m["forgetting"], m["bwt"]], [0.6, 0.3, -0.2])
    net = nn.Linear(1, 1, bias=False)
    net.weight.data.fill_(3)
    assert penalty(net, [([t.tensor([[4.0]])], [t.tensor([[1.0]])])]).item() == 8
    net = nn.Linear(1, 2, bias=False)
    net.weight.data.zero_()
    f, _ = fisher(net, t.ones(1, 1), t.zeros(1, dtype=t.long), t.zeros(2))
    assert t.allclose(f[0], t.full((2, 1), 0.25))
    q = t.randn(4, 3)
    assert abs(distill(q, q, 2).item()) < 1e-5 and distill(q, -q, 2) > 0
    for strategy in ("Reservoir", "Random", "Balanced"):
        buf = Buffer(5, strategy, 42)
        for k in range(60):
            buf.add(t.tensor(k), k % 2, 0)
        assert len(buf.data) == 5 and buf.changes and len(buf.sample(10)) == 10
    data, meta = tasks(dict(samples=80))
    assert sorted(sum([v[2] for v in data], [])) == list(range(10))
    assert all(
        not set(map(lambda x: x.numpy().tobytes(), tr[0])).intersection(
            x.numpy().tobytes() for x in te[0]
        )
        for tr, te, _ in data
    )
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        run(dict(epochs=1, samples=100), p, lambda x: None)
        report = json.loads((p / "metrics.json").read_text())
        assert len(report) == 5 and all(v["weight_delta"] > 0 for v in report.values())
        assert report["Replay"]["replay_examples"] > 0 and report["EWC"]["importance"]
        assert len(report["Naive"]["matrix"]) == 5 and load_file(
            p / "EWC-5.safetensors"
        )
        for scenario in ["Task", "Permuted", "Rotated"]:
            run(
                dict(scenario=scenario, samples=50, epochs=1, algorithm="LwF"),
                p,
                lambda x: None,
            )
        try:
            run({}, p, stop=lambda: True)
        except InterruptedError:
            pass
        else:
            raise AssertionError()
    print("PASS")


if __name__ == "__main__":
    test()
