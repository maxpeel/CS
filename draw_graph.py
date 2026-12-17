"""Рисунок взвешенного графа. При пересечениях показываем матрицу связей."""
from collections import Counter
from xml.sax.saxutils import escape


INK = "#102f46"
MUTED = "#426076"
TEAL = "#006b65"
AMBER = "#974010"


def text(x, y, value, size=17, color=INK, align="start", weight=400):
    return (f'<text x="{x}" y="{y}" text-anchor="{align}" fill="{color}" '
            f'font-size="{size}" font-weight="{weight}">{escape(str(value))}</text>')


def box(x, y, w, h, color, r=0):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>'


def arrows(graph, unknown):
    processes, calls = graph.processes, graph.calls
    total = graph.frequencies()
    by_process = Counter()
    for p, _, w in graph.edges:
        by_process[p] += w
    height = 100 * max(len(processes), len(calls))

    def positions(nodes):
        return {n: 146 + (2*i+1)*height//(2*len(nodes)) for i, n in enumerate(nodes)}

    left, right = positions(processes), positions(calls)
    x1 = max(200, 106 + 17 * max(map(len, processes)))
    x2 = x1 + 332
    width = x2 + max(428, 190 + 17 * max(map(len, calls)))
    body = [text(40, 131, "ПРОЦЕСС", 15, MUTED, weight=700),
            text(x2, 131, "ТИП ВЫЗОВА", 15, MUTED, weight=700),
            text(width-56, 131, "ВСЕГО", 15, MUTED, "end", 700)]
    for p, y in left.items():
        body.extend([box(40, y-32, x1-40, 64, INK, 10),
                     text(60, y+7, p, 21, "white", weight=700),
                     text(x1-18, y+7, by_process[p], 19, "#b2f3e3", "end", 700)])
    for c, y in right.items():
        tone = AMBER if c in unknown else TEAL
        body.extend([box(x2, y-32, width-x2-40, 64, "#fff0dc" if c in unknown else "#dcf3ef", 10),
                     text(x2+20, y+7, c + (" *" if c in unknown else ""), 20, tone, weight=700),
                     text(width-60, y+7, total[c], 20, tone, "end", 700)])
    def ports(nodes, keys):
        counts = Counter(keys)
        used = Counter()
        for key in keys:
            offset = (2*used[key] + 1 - counts[key]) * 10
            used[key] += 1
            yield nodes[key] + offset

    starts = ports(left, [p for p, _, _ in graph.edges])
    ends = ports(right, [c for _, c, _ in graph.edges])
    for (_, c, w), y1, y2 in zip(graph.edges, starts, ends, strict=True):
        x, y = (x1+x2)//2, (y1+y2)//2
        tone = AMBER if c in unknown else TEAL
        thick = min(8, 2 + w.bit_length())
        body.extend([f'<path d="M{x1} {y1} C{x} {y1} {x+16} {y2} {x2-16} {y2}" '
                     f'fill="none" stroke="{tone}" stroke-width="{thick}"/>',
                     f'<path d="M{x2-18} {y2-8} l16 8 -16 8 Z" fill="{tone}"/>',
                     box(x-22, y-17, 44, 34, "white", 10),
                     text(x, y+7, w, 20, tone, "middle", 700)])
    return width, height+146, body, "Числа у узлов показывают суммы событий, на стрелках указаны веса рёбер."


def matrix(graph, unknown):
    # Храним и рисуем только непустые ячейки, включая события вне словаря.
    calls, processes = graph.calls, graph.processes
    start = max(250, 80 + 15*max(map(len, calls)))
    step = max(64, 22 + 13*max(map(len, processes)), 16 + 10*len(str(max(w for _, _, w in graph.edges))))
    width = max(960, start + step*len(processes) + 40)
    xs = {p: start + step*i for i, p in enumerate(processes)}
    ys = {c: 148 + i*36 for i, c in enumerate(calls)}
    body = [text(40, 130, "ТИП ВЫЗОВА", 15, MUTED, weight=700)]
    for p, x in xs.items():
        body.append(text(x+step//2, 130, p, 16, INK, "middle", 700))
    for i, (c, y) in enumerate(ys.items()):
        if i % 2 == 0:
            body.append(box(32, y, width-64, 36, "#edf3f7"))
        body.append(text(40, y+24, c + (" *" if c in unknown else ""), 16, AMBER if c in unknown else INK))
    for p, c, w in graph.edges:
        body.append(box(xs[p]+2, ys[c]+2, step-4, 32, AMBER if c in unknown else TEAL, 4))
        body.append(text(xs[p]+step//2, ys[c]+24, w, 16, "white", "middle", 700))
    return width, 160+len(calls)*36, body, "В столбцах указаны процессы. Число в ячейке даёт вес ребра от процесса к типу."


def render(graph, unknown_types=()):
    unknown = set(unknown_types)
    targets = [c for _, c, _ in graph.edges]
    simple = (len(graph.processes) <= 3 and len(graph.calls) <= 3 and targets == sorted(targets)
              and graph.frequencies().total() < 1000)
    width, bottom, body, note = (arrows if simple else matrix)(graph, unknown)
    height = bottom + (100 if unknown else 70)
    title = "Граф системных вызовов"
    summary = (f"Процессов {len(graph.processes)}   ·   Типов вызовов {len(graph.calls)}   ·   "
               f"Рёбер {len(graph.edges)}   ·   Событий {graph.frequencies().total()}")
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc" '
             'font-family="Arial, sans-serif">',
             f'<title id="title">{title}</title>', f'<desc id="desc">{summary}. {note}</desc>',
             box(0, 0, width, height, "#f8fafc"), text(40, 48, title, 31, weight=700),
             text(40, 80, summary, 18, MUTED), box(40, 100, width-80, 1, "#c6d7e2"),
             *body, box(40, bottom+6, width-80, 1, "#c6d7e2"), text(40, bottom+43, note, 18, MUTED)]
    if unknown:
        parts.append(text(40, bottom+73, "* Тип вне словаря. Модель не учитывает эти события.", 17, AMBER))
    return ("\n".join(parts) + "\n</svg>\n").encode("utf8")
