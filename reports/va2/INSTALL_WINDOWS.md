# V-A2 · установка в существующий COS1 на Windows

Для просмотра достаточно открыть выполненный Notebook или распаковать COS1_VA2_PILOT.zip: в каталоге reports находятся научный отчёт и два QC, в pilot_va2 — готовые массивы, таблицы и рисунки. Чтобы повторить обработку, нужны оригиналы.

**1. Добавьте код.** Распакуйте COS1_VA2_UPDATE.zip в отдельную папку, например D:\Downloads\COS1_VA2_UPDATE. Не распаковывайте поверх проекта. Откройте PowerShell в корне **существующего** COS1, где лежат pyproject.toml и .venv. Выполните (путь к распакованному обновлению замените при необходимости):

```powershell
$patch = "D:\Downloads\COS1_VA2_UPDATE"
.\.venv\Scripts\python.exe "$patch\install_va2.py" --project . --apply
.\.venv\Scripts\python.exe -m pip install -r requirements\va2-excel.txt
```

Установка проверяет неизменность необходимых модулей V-A и SHA-256 всех добавлений **перед** копированием. Идентичные файлы пропускает, при конфликте локального содержимого завершает работу. Без --apply это только просмотр. Исходные модули, pyproject.toml, .idea, .venv, старые Notebook и результаты не заменяются. Используется обычный импорт уже установленного editable-пакета. Если окружение ранее не было настроено, команда из корня: .\.venv\Scripts\python.exe -m pip install -e ".[dev]". Не требуется менять Sources Root. Единственная отдельная зависимость нового чтения Excel — openpyxl 3.1.x (проверено 3.1.5).

Файлы, добавляемые в проект: configs/stage5/va2.json, requirements/va2-excel.txt, src/cos1/va2/{__init__.py, sources.py, representation.py, experiment.py, figures.py, export_readme.md}, tests/test_va2.py, notebooks/05_excel_paderborn_multi_representation.ipynb, reports/va2/INSTALL_WINDOWS.md. Точный машинный список и хеши — va2_update_manifest.json внутри ZIP. Сам установщик и его манифест остаются рядом с распакованным обновлением.

**2. Укажите внешнее хранилище.** Положите в D:\COS1_DATA\excel только хор.xlsx, ДНК.xlsx, ДВК.xlsx. В D:\COS1_DATA\raw должны находиться оригинальные MAT со следующими именами (вложенные папки допустимы, только один файл с каждым именем):

| Для экспорта (4) | Только QC (3) |
|---|---|
| N15_M07_F10_K001_1.mat | N15_M07_F10_K002_18.mat |
| N15_M07_F10_K003_1.mat | N15_M07_F10_KA22_18.mat |
| N15_M07_F10_KA04_5.mat | N15_M07_F10_KA04_1.mat |
| N15_M07_F10_KA22_1.mat | |

Если эти MAT уже в вашем внешнем raw, копировать их не нужно. Если используете вложения чата с суффиксами вида «(2)», создайте в raw **копии** с указанными каноническими именами, не редактируя оригинал. Хеши сверяются с журналом QC. K003_1 и KA04_1 — из предыдущей поставки MAT или из вашего внешнего хранилища; остальные пять есть в текущих вложениях. Каталог прежнего QC должен содержать recordings.csv и config_snapshot.json из **20261201T140343425370Z**. Распакованный локальный V-A нужен только для дополнительной сверки peaks.csv.

**3. Запустите JupyterLab тем же интерпретатором** из этого PowerShell:

```powershell
$env:COS1_DATA_ROOT = "D:\COS1_DATA"
$env:COS1_QC_DIR = "D:\COS1_DATA\runs\20261201T140343425370Z"
# Необязательно: включить сверку 32 строк с локальным V-A (укажите реальный путь).
# $env:COS1_VA_PEAKS = "D:\COS1_DATA\runs_va\20261201T190042175751Z\peaks.csv"
.\.venv\Scripts\python.exe -m jupyterlab
```

Откройте notebooks/05_excel_paderborn_multi_representation.ipynb → выберите ядро существующей .venv → **Run → Run All Cells**. В PyCharm с поддержкой Notebook можно выбрать тот же интерпретатор и запустить Run All; при запуске GUI вне этого PowerShell переменные могут не унаследоваться — задайте root и qc в первой кодовой ячейке. По умолчанию результат записывается во внешнюю папку COS1_DATA_ROOT/runs_va2/с-временной-меткой, а не в Git. Сохраните выполненный Notebook под другим именем, если хотите оставить поставленный пример неизменным.

**Без Notebook** (после установки и задания переменных):

```powershell
.\.venv\Scripts\python.exe -m cos1.va2.experiment
# Либо указать новый выходной каталог и эталон V-A для численной сверки:
.\.venv\Scripts\python.exe -m cos1.va2.experiment --output "D:\COS1_DATA\my_va2_run" --va-peaks "D:\COS1_DATA\runs_va\20261201T190042175751Z\peaks.csv"
# Только проверить готовый распакованный экспорт (оригиналы не нужны):
.\.venv\Scripts\python.exe -m cos1.va2.experiment --verify "D:\Downloads\COS1_VA2_PILOT\pilot_va2"
# Все тесты, включая десять реальных источников:
$env:COS1_VA2_REAL_ROOT = $env:COS1_DATA_ROOT
.\.venv\Scripts\python.exe -m pytest -q
```

Каждая команда обработки пишет только в новую папку. Для эксперимента скопируйте configs/stage5/va2.json под своим именем. Укажите --config ВАША_КОПИЯ.json в CLI или COS1_VA2_CONFIG в Notebook. Меняйте band (она должна входить в comparison_bands), segment_seconds, overlap, fft_range_hz/env_range_hz, group_widths_hz, stft.nperseg/noverlap/window/range_hz/scale/log_db/enabled. По умолчанию все массивы линейны. При смене длины ширина групп должна быть кратна нативному шагу ДПФ. Для произвольной частоты и окна нужен целый шаг сегментации и допустимое целое выходное число отсчётов. Не меняйте пины старого QC для обхода несовпадения хеша. Для будущего источника нужен собственный проверенный адаптер (см. ADAPTERS), сведения о полосе тракта, метки и происхождение; DSP общий. Путь raw, ZIP с данными, runs_va2 и глобальные настройки PyCharm в репозиторий не добавляйте.
