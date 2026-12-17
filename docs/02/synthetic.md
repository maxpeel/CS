# Как учитываются повторы

[Паспорт данных](passport.md) · [Тесты](../../test_data.py) · [Воспроизведение](reproduce.md)

Это искусственный пример из теста `test_repetitions_and_local_ids`. В памяти создаётся архив с двумя файлами. В `name.txt` записано `C:/Documents/tool.exe,pid=7`. В `ZwReadFile.txt` лежат четыре строки.

```text
Time=42,Pid=7,MethodName=ZwReadFile,ProcessName=\Documents\tool.exe
Time=42,Pid=7,MethodName=ZwReadFile,ProcessName=\Documents\tool.exe
Time=42,Pid=7,MethodName=ZwReadFile,ProcessName=\Documents\tool.exe
Time=43,Pid=7,MethodName=ZwReadFile,ProcessName=\Documents\tool.exe
```

У единственного процесса ключ `p1`. У первых трёх событий совпадают время, процесс и метод. Нормализатор сохраняет их одной строкой с кратностью 3. Четвёртое событие получает отдельную строку.

```csv
time_raw,process,call,multiplicity
42,p1,ZwReadFile,3
43,p1,ZwReadFile,1
```

В двух строках сохранились все четыре вызова. Единица времени неизвестна. Тест проверяет преобразование записей в памяти. Для допуска реального запуска к анализу дополнительно нужен [полный комплект файлов](passport.md).
