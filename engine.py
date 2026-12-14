from data import *
import torch as t, torch.nn.functional as F, torch.nn as nn, copy, csv, json, random, html
from safetensors.torch import save_file

t.set_num_threads(3)
algorithms = ["Naive", "Replay", "EWC", "LwF", "Joint"]


def metrics(rows):
    last = rows[-1]
    n = len(last)
    return dict(
        average=float(np.mean(last)),
        forgetting=float(
            np.mean([max(r[j] for r in rows[j:]) - last[j] for j in range(n - 1)])
        )
        if n > 1
        else None,
        bwt=float(np.mean([last[j] - rows[j][j] for j in range(n - 1)]))
        if n > 1
        else None,
        final_task=last[-1],
    )


def penalty(net, memory):
    return (
        sum(
            (f * (q - ref) ** 2).sum()
            for fisher, refs in memory
            for f, q, ref in zip(fisher, net.parameters(), refs)
        )
        * 0.5
    )


def distill(s, tgt, temp):
    return temp**2 * F.kl_div(
        F.log_softmax(s / temp, 1), F.softmax(tgt / temp, 1), reduction="batchmean"
    )


class Buffer:
    def __init__(self, cap, mode, seed):
        self.data = []
        self.n = 0
        self.cap = cap
        self.mode = mode
        self.r = random.Random(seed)
        self.changes = []

    def add(self, x, y, k):
        self.n += 1
        if not self.cap:
            return
        entry = (x.clone(), int(y), k)
        if len(self.data) < self.cap:
            self.data.append(entry)
            return
        if self.mode == "Reservoir":
            j = self.r.randrange(self.n)
        elif self.mode == "Balanced":
            from collections import Counter

            counts = Counter(a[1] for a in self.data)
            if counts[int(y)] >= max(counts.values()):
                return
            j = self.r.choice(
                [
                    i
                    for i, a in enumerate(self.data)
                    if counts[a[1]] == max(counts.values())
                ]
            )
        else:
            j = self.r.randrange(self.cap)
        if j < self.cap:
            self.data[j] = entry
            self.changes.append((self.n, j, k))

    def sample(self, n):
        return self.r.choices(self.data, k=n)


def model(kind, h, n, drop, act):
    activation = {"ReLU": nn.ReLU, "GELU": nn.GELU}[act]
    if kind == "CNN":
        return nn.Sequential(
            nn.Conv2d(1, 12, 3, padding=1),
            activation(),
            nn.MaxPool2d(2),
            nn.Conv2d(12, 20, 3, padding=1),
            activation(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(980, n),
        )
    layers = [nn.Flatten()]
    d = 784
    for _ in range({"Linear": 0, "MLP": 1, "Deep": 3}[kind]):
        layers.extend([nn.Linear(d, h), activation(), nn.Dropout(drop)])
        d = h
    return nn.Sequential(*layers, nn.Linear(d, n))


def tasks(cfg):
    g = cfg.get
    seed = int(g("seed", 42))
    rng = np.random.default_rng(seed)
    n = int(g("tasks", 5))
    samples = int(g("samples", 500))
    scenario = g("scenario", "Class")
    if not 2 <= n <= 10 or not 32 <= samples <= 3000:
        raise ValueError("Use 2–10 tasks and 32–3000 examples per task")
    if g("folder"):
        x, y, names, bad = custom(g("folder"), 28, "L")
        _, idx = np.unique(x.reshape(len(x), -1), axis=0, return_index=True)
        rng.shuffle(idx)
        cut = len(idx) // 5
        xt, yt = x[idx[:cut]], y[idx[:cut]]
        x, y = x[idx[cut:]], y[idx[cut:]]
        digest = hashlib.sha256(
            x.tobytes() + y.tobytes() + xt.tobytes() + yt.tobytes()
        ).hexdigest()
    else:
        x, y, xt, yt = digits()
        names = list(map(str, range(10)))
        digest = sha
    domain = scenario in ["Permuted", "Rotated"]
    if len(names) < 2 or (not domain and n > len(names)):
        raise ValueError("Too few classes")
    groups = (
        [np.arange(len(names)) for _ in range(n)]
        if domain
        else np.array_split(np.arange(len(names)), n)
    )
    if scenario == "Task" and min(map(len, groups)) < 2:
        raise ValueError("Task-aware heads require at least two classes each")
    order = list(range(n))
    if g("order") == "Reverse":
        order.reverse()
    if g("order") == "Shuffle":
        random.Random(seed).shuffle(order)
    if g("custom"):
        order = [int(v) - 1 for v in g("custom").split(",")]
        if sorted(order) != list(range(n)):
            raise ValueError("Specify a permutation of 1 to task count")
    result = []
    for i in range(n):
        perm = rng.permutation(784)

        def split(x, y, size):
            ids = rng.permutation(np.flatnonzero(np.isin(y, groups[i])))[:size]
            if len(ids) < 2:
                raise ValueError("Insufficient data per split")
            a = x[ids]
            if scenario == "Permuted" and i:
                a = a.reshape(-1, 784)[:, perm].reshape(-1, 28, 28)
            if scenario == "Rotated" and i:
                a = np.stack(
                    [np.asarray(Image.fromarray(v).rotate(120 * i / n)) for v in a]
                )
            return t.from_numpy(a).float()[:, None] / 255, t.tensor(
                y[ids], dtype=t.long
            )

        tr = split(x, y, samples)
        te = split(xt, yt, 400)
        result.append((tr, te, groups[i].tolist()))
    return [result[j] for j in order], dict(order=order, classes=names, hash=digest)


def fisher(net, x, y, mask):
    net.eval()
    f = [t.zeros_like(q) for q in net.parameters()]
    for a, b in zip(x, y):
        grads = t.autograd.grad(
            F.cross_entropy(net(a[None]) + mask, b[None]), tuple(net.parameters())
        )
        for v, z in zip(f, grads):
            v.add_(z.square() / len(x))
    return f, [q.detach().clone() for q in net.parameters()]


def run(cfg, p, emit=print, stop=lambda: False):
    g = cfg.get
    seed = int(g("seed", 42))
    dev = g("device", "cpu")
    batch = int(g("batch", 64))
    epochs = int(g("epochs", 3))
    h = int(g("hidden", 96))
    cap = int(g("capacity", 100))
    ratio = float(g("ratio", 0.5))
    temp = float(g("temperature", 2))
    lam = float(g("strength", 100))
    alpha = float(g("alpha", 1))
    budget = float(g("minutes", 10)) * 60
    if not (
        1 <= epochs <= 50
        and 4 <= batch <= 256
        and 8 <= h <= 512
        and 0 <= cap <= 5000
        and 0 <= ratio <= 2
        and 0 < temp <= 20
        and 0 <= lam <= 1e6
        and 0 <= alpha <= 100
        and 0 < budget <= 3600
    ):
        raise ValueError("Configuration exceeds limits")
    start = clock()

    def check():
        if stop():
            raise InterruptedError()
        if clock() - start > budget:
            raise TimeoutError("Training time limit reached")

    data, info = tasks(cfg)
    n = len(info["classes"])
    taskaware = g("scenario") == "Task"
    info.update(
        config=cfg,
        hardware=hardware(),
        runtime=t.__version__,
        groups=[r[2] for r in data],
    )
    (p / "config.json").write_text(json.dumps(info))

    def strip(samples, path):
        Image.fromarray(
            (t.cat([v.squeeze() for v in samples], 1) * 255).byte().numpy()
        ).save(path)

    strip([a[0][0] for a, _, _ in data], p / "tasks.png")
    mask = t.zeros(len(data), n, device=dev)
    if taskaware:
        mask.fill_(-1e6)
        for i, (_, _, classes) in enumerate(data):
            mask[i, classes] = 0
    report = {}
    methods = algorithms if g("algorithm", "Compare") == "Compare" else [g("algorithm")]
    for method in methods:
        check()
        if method not in algorithms:
            raise ValueError("Unknown method")
        t.manual_seed(seed)
        shuffle = t.Generator().manual_seed(seed)
        if dev == "cuda":
            t.cuda.reset_peak_memory_stats()
        net = model(
            g("model", "MLP"), h, n, float(g("drop", 0)), g("activation", "ReLU")
        ).to(dev)
        initial = next(net.parameters()).detach().clone()
        opt = t.optim.AdamW(
            net.parameters(),
            lr=float(g("lr", 0.003)),
            weight_decay=float(g("decay", 0.001)),
        )
        buffer = Buffer(cap, g("strategy", "Reservoir"), seed)
        memory = []
        teacher = None
        rows = []
        history = []
        extra = 0
        peak = 0
        then = clock()
        joint = method == "Joint"
        train = [(a, b, t.full((len(b),), k)) for k, ((a, b), _, _) in enumerate(data)]
        stages = [tuple(t.cat(x) for x in zip(*train))] if joint else train
        importance = []
        for i, (x, y, ids) in enumerate(stages):
            for epoch in range(epochs):
                net.train()
                losses = []
                for j in t.randperm(len(x), generator=shuffle).split(batch):
                    check()
                    a, b, group = x[j], y[j], ids[j]
                    if method == "Replay" and buffer.data and int(len(j) * ratio):
                        samples = buffer.sample(int(len(j) * ratio))
                        extra += len(samples)
                        u, v, z = zip(*samples)
                        a = t.cat([a, t.stack(u)])
                        b = t.cat([b, t.tensor(v)])
                        group = t.cat([group, t.tensor(z)])
                    a, b, group = a.to(dev), b.to(dev), group.to(dev)
                    opt.zero_grad()
                    pred = net(a)
                    loss = F.cross_entropy(pred + mask[group], b)
                    reg = kd = None
                    if memory:
                        reg = lam * penalty(net, memory)
                        loss = loss + reg
                    if teacher is not None:
                        with t.no_grad():
                            soft = teacher(a)
                        prev = [d[2] for d in data[:i]]
                        heads = prev if taskaware else [sorted(set(sum(prev, [])))]
                        kd = sum(
                            distill(pred[:, cols], soft[:, cols], temp)
                            for cols in heads
                        ) / len(heads)
                        loss = loss + alpha * kd
                    if not t.isfinite(loss):
                        raise ValueError("Divergent loss")
                    loss.backward()
                    opt.step()
                    losses.append(loss.item())
                peak = max(peak, psutil.Process().memory_info().rss)
                event = dict(
                    method=method,
                    task=i + 1,
                    epoch=epoch + 1,
                    loss=float(np.mean(losses)),
                    seconds=clock() - then,
                )
                if reg is not None:
                    event["regularizer"] = reg.item()
                if kd is not None:
                    event["distillation"] = kd.item()
                if method == "Replay":
                    event["buffer"] = len(buffer.data)
                history.append(event)
                emit(event)
            net.eval()
            row = []
            with t.no_grad():
                for k, (_, (u, v), _) in enumerate(data if joint else data[: i + 1]):
                    logits = net(u.to(dev))
                    if taskaware:
                        logits += mask[k]
                    row.append((logits.argmax(1).cpu() == v).float().mean().item())
            rows.append(row)
            emit(dict(method=method, row=row))
            if method == "Replay":
                for a, b in zip(x, y):
                    buffer.add(a, b, i)
            if method == "EWC":
                f, s = fisher(net, x[:32].to(dev), y[:32].to(dev), mask[i])
                importance.append(
                    {
                        name: dict(
                            mean=fi.mean().item(),
                            maximum=fi.max().item(),
                            drift=(q.detach() - memory[-1][1][j]).norm().item()
                            if memory
                            else None,
                        )
                        for j, ((name, q), fi) in enumerate(
                            zip(net.named_parameters(), f)
                        )
                    }
                )
                memory.append((f, s))
            if method == "LwF":
                teacher = copy.deepcopy(net).eval().requires_grad_(False)
            save_file(net.state_dict(), p / f"{method}-{i + 1}.safetensors")
        params = sum(q.numel() for q in net.parameters())
        out = (
            metrics(rows)
            if not joint
            else dict(
                average=float(np.mean(row)),
                forgetting=None,
                bwt=None,
                final_task=row[-1],
            )
        )
        out.update(
            seconds=clock() - then,
            parameters=params,
            weights_bytes=params * 4,
            peak_rss_MB=peak / 1e6,
            peak_cuda_MB=t.cuda.max_memory_allocated() / 1e6 if dev == "cuda" else None,
            replay_examples=extra,
            buffer_bytes=len(buffer.data) * 784 * 4,
            matrix=rows,
            importance=importance,
            weight_delta=float((next(net.parameters()).detach() - initial).abs().max()),
        )
        if buffer.data:
            strip([d[0] for d in buffer.data[:16]], p / "buffer.png")
            out["stored"] = [(y, k) for _, y, k in buffer.data]
            (p / "replacements.json").write_text(json.dumps(buffer.changes))
        with (p / (method + ".csv")).open("w", newline="") as f:
            csv.writer(f).writerows(rows)
        with (p / (method + "-history.csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, sorted(set().union(*(v.keys() for v in history))))
            w.writeheader()
            w.writerows(history)
        report[method] = out
        (p / "metrics.json").write_text(json.dumps(report, indent=2))
        emit(dict(done=method, metrics=out))
    lines = [
        "# Experiment",
        "Method | Accuracy | Forgetting | BWT | Seconds",
        "---|---|---|---|---",
    ]
    for k, v in report.items():
        lines.append(
            " | ".join(
                [k] + [str(v[j]) for j in ["average", "forgetting", "bwt", "seconds"]]
            )
        )
    md = "\n".join(lines)
    (p / "report.md").write_text(md)
    (p / "report.html").write_text("<pre>" + html.escape(md) + "</pre>")
