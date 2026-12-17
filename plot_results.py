"""Рисунок по опубликованной сводке. Для построения не нужны журналы и веса."""
from xml.sax.saxutils import escape

from evaluate import DOC, SEEDS, read

INK, MUTED, LINE = "#162f46", "#425c70", "#d7e2e9"
TEAL, BLUE, RUST = "#007568", "#3157a3", "#ab4629"


def figure(report):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="584" '
           'viewBox="0 0 1080 584" role="img" aria-labelledby="title desc">',
           '<title id="title">Результаты на отложенных запусках</title>',
           '<desc id="desc">Слева показана macro-F1, справа число ложных тревог и пропусков. '
           'Все значения подписаны.</desc>',
           '<rect width="1080" height="584" fill="white"/>',
           '<g font-family="Segoe UI, Arial, sans-serif">']

    def text(x, y, value, size=17, color=INK, weight=400, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" '
                   f'font-size="{size}" font-weight="{weight}">{escape(str(value))}</text>')

    def rect(x, y, w, h, color):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    def position(value):
        return round(215 + (value-0.90)*8100, 2)

    text(34, 45, "Сравнение на 297 запусках", 30, weight=700)
    text(35, 78, "182 чистых и 115 вредоносных  ·  Число рядом с названием сети обозначает seed.",
         18, MUTED)
    rect(35, 101, 1010, 1, LINE)
    text(35, 139, "Модель", 20, weight=600)
    text(215, 139, "Macro-F1", 20, weight=600)
    text(666, 139, "Ложные тревоги", 19, BLUE, 600)
    text(875, 139, "Пропуски", 19, RUST, 600)
    for col in range(5):
        x = position(0.90+col/100)
        rect(x, 163, 1, 334, LINE)
        text(x, 520, f"0,{90+col}", 15, MUTED, anchor="middle")
    for x in (666, 875):
        for k in (0, 7, 14):
            rect(x+k*9, 163, 1, 334, LINE)
            text(x+k*9, 520, k, 15, MUTED, anchor="middle")
    rect(35, 208, 1010, 1, LINE)
    rect(35, 351, 1010, 1, LINE)
    rows = [("baseline", "Регрессия", MUTED)]
    for mode, label, color in [("control", "Контроль", INK), ("gnn", "GNN", TEAL)]:
        rows.extend((f"{mode}-{s}", f"{label}  ·  {s}", color) for s in SEEDS)
    for i, (name, label, color) in enumerate(rows):
        row = report["models"][name]
        y = 182 + i*45 + 8*(i >= 1) + 8*(i >= 4)
        text(35, y+6, label, 18, color, 600)
        value = row["macro_f1"]
        x = position(value)
        out.append(f'<circle cx="{x}" cy="{y}" r="7" fill="{color}"/>')
        text(625, y+6, f"{value:.4f}".replace(".", ","), 18, color, 600, "end")
        for start, count, fill in [(666, row["matrix"][0][1], BLUE),
                                   (875, row["matrix"][1][0], RUST)]:
            rect(start, y-6, count*9, 12, fill)
            text(start+165, y+6, count, 18, fill, 600, "end")
    text(35, 561, "Шкала macro-F1 увеличена от 0,90 до 0,94. Для обоих видов ошибок шкала одинакова.",
         16, MUTED)
    return ("\n".join(out + ["</g>", "</svg>"]) + "\n").encode("utf8")


if __name__ == "__main__":
    (DOC / "comparison.svg").write_bytes(figure(read(DOC / "summary.json")))
