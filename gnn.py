"""Взвешенная передача сообщений в двудольном графе одного запуска или их пакета."""
from dataclasses import dataclass
import json

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit

from split_runs import digest


@dataclass
class Batch:
    z: np.ndarray
    pool: csr_matrix
    incoming: csr_matrix
    outgoing: csr_matrix
    unknown: list[int]


def pack(graphs, transform, messages):
    """Сначала исключить неизвестные типы, включая процессы без известных событий."""
    index = {k: j for j, k in enumerate(transform["vocabulary"])}
    n, d = len(graphs), len(index)
    counts = np.zeros((n, d))
    owners, rows, cols, weights, unknown = [], [], [], [], []
    for i, graph in enumerate(graphs):
        processes = {}
        missing = 0
        for p, call, w in graph.edges:
            if call not in index:
                missing += w
                continue
            j = index[call]
            counts[i, j] += w
            if p not in processes:
                processes[p] = len(owners)
                owners.append(i)
            if messages:
                rows.append(processes[p])
                cols.append(j)
                weights.append(w)
        unknown.append(missing)
    # В контроле обе матрицы пусты. Остаются только типы, частоты и число процессов.
    m = len(owners)
    pool = csr_matrix((np.full(m, 0.2), (owners, np.arange(m))), shape=(n, m))
    values = np.log1p(weights) / 6
    incoming = csr_matrix((values, (rows, cols)), shape=(m, d))
    offsets = np.asarray(owners, dtype=int)[np.asarray(rows, dtype=int)] * d
    outgoing = csr_matrix((values / 5, (offsets + np.asarray(cols, dtype=int), rows)),
                          shape=(n * d, m))
    z = (np.log1p(counts) - transform["mean"]) / transform["scale"]
    return Batch(z, pool, incoming, outgoing, unknown)


def initialize(d, width, seed):
    rng = np.random.default_rng(seed)
    return dict(W=rng.normal(size=(d, width)) / np.sqrt(d), b=np.zeros(width),
                v=rng.normal(size=width) / np.sqrt(width), a=np.zeros(width),
                u=rng.normal(size=width) / np.sqrt(width), bias=np.zeros(1))


def forward(x, params):
    """Общие для всех графов параметры. Строка результата соответствует целому запуску."""
    h = np.tanh(x.incoming @ params["W"] + params["b"])
    response = h @ params["v"]
    types = x.z + (x.outgoing @ response).reshape(x.z.shape)
    hidden = np.tanh(types @ params["W"] + params["a"])
    logits = hidden @ params["u"] + x.pool @ response + params["bias"]
    return logits, h, types, hidden


def objective(x, y, params, penalty):
    """Средняя двоичная кросс-энтропия, штраф L2 и градиенты по всем параметрам."""
    logits, h, types, hidden = forward(x, params)
    loss = np.mean(np.logaddexp(0, logits) - y * logits)
    delta = (expit(logits) - y) / len(y)
    dh = np.outer(delta, params["u"]) * (1 - hidden**2)
    dt = dh @ params["W"].T
    dr = x.pool.T @ delta + x.outgoing.T @ dt.ravel()
    dp = np.outer(dr, params["v"]) * (1 - h**2)
    grads = dict(W=types.T @ dh + x.incoming.T @ dp, b=dp.sum(0), v=h.T @ dr,
                 a=dh.sum(0), u=hidden.T @ delta, bias=np.array([delta.sum()]))
    for k in ("W", "v", "u"):
        loss += penalty * np.sum(params[k]**2) / 2
        grads[k] += penalty * params[k]
    return loss, grads


def fit(x, y, seed, *, width, rate, penalty, epochs):
    """Один шаг Adam на всём обучении за эпоху. Выдавать независимые снимки весов."""
    params = initialize(x.z.shape[1], width, seed)
    first = {k: np.zeros_like(p) for k, p in params.items()}
    second = {k: np.zeros_like(p) for k, p in params.items()}
    for step in range(1, max(epochs) + 1):
        loss, grads = objective(x, y, params, penalty)
        if not np.isfinite(loss):
            raise ArithmeticError("Нечисловая функция потерь")
        for k, g in grads.items():
            first[k] = 0.9 * first[k] + 0.1 * g
            second[k] = 0.999 * second[k] + 0.001 * g**2
            m = first[k] / (1 - 0.9**step)
            v = second[k] / (1 - 0.999**step)
            params[k] -= rate * m / (np.sqrt(v) + 1e-8)
        if step in epochs:
            yield step, {k: v.copy() for k, v in params.items()}


def load(path, expected_sha256):
    if digest(path) != expected_sha256:
        raise ValueError("Изменились сохранённые параметры сети")
    model = json.loads(path.read_bytes())
    params = {k: np.asarray(v, dtype=float) for k, v in model["weights"].items()}
    shapes = initialize(len(model["vocabulary"]), model["width"], 0)
    if set(params) != set(shapes) or any(p.shape != shapes[k].shape or
                                         not np.isfinite(p).all() for k, p in params.items()):
        raise ValueError("Некорректные веса")
    return model | dict(weights=params)


def predict(model, graph):
    x = pack([graph], model, model["messages"])
    score = expit(forward(x, model["weights"])[0]).item()
    return dict(score=score, label=int(score >= model["threshold"]), unknown_events=x.unknown[0])
