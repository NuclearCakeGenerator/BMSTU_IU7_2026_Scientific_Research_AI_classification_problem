# Воспроизведение исследования

Эксперимент сравнивает логистическую регрессию без балансировки, RUS, SMOTE, веса классов, сбалансированный случайный лес, ADASYN, ROS, CTGAN и TVAE. Один запуск формирует таблицы, графики, числовые выводы и исходные данные замеров для отчёта.

## Запуск на Windows

1. Открой корневую папку проекта в VS Code и открой терминал PowerShell. Для нового окружения используй Windows CPython 3.12 x64. В исходном запуске использован Python 3.12.12. Для сборки PDF нужны TeX Live с `latexmk`, `pdflatex` и `biber` в `PATH` и файл `document/technical_specification.pdf`. В этой рабочей папке данные, окружение и TeX уже подготовлены.
2. Скачай [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) и распакуй `creditcard.csv` в `data/creditcard.csv`. Сверить файл можно командой `Get-FileHash .\data\creditcard.csv -Algorithm SHA256`. SHA-256 опубликован в приложении к отчёту и в `document/generated/results.json`.
3. Если окружение нужно создать заново, выполни первые две команды. Для повторного расчёта используй последнюю команду.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\experiment\run.py
~~~

Если команда `py` недоступна, для создания среды укажи полный путь к установленному Windows CPython 3.12. В VS Code команда **Python: Select Interpreter** позволяет проверить путь до запуска. Если данные лежат в другом месте, передай `--data "C:\путь\creditcard.csv"`.

## Jupyter в VS Code

Для разового расчёта достаточно терминала. VS Code удобнее браузера, если ты одновременно редактируешь LaTeX, проверяешь изменения через Git или хочешь пройти по коду от таблицы к расчёту. JupyterLab в браузере подходит для просмотра ячеек и графиков и использует ту же среду Python.

1. Установи расширения Microsoft **Python** (`ms-python.python`) и **Jupyter** (`ms-toolsai.jupyter`). Они указаны в рекомендациях этого проекта. [Руководство VS Code по Jupyter](https://code.visualstudio.com/docs/datascience/jupyter-notebooks)
2. Установи зависимости блокнота в то же окружение командой `.\.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt`. В подготовленной рабочей папке они уже установлены.
3. Открой `research.ipynb`. В правом верхнем углу выбери **Select Kernel → Python Environments → .venv**. Нужен интерпретатор `.venv\Scripts\python.exe`. Нажми **Run All** на панели блокнота. Первая ячейка запускает расчёт, следующие показывают результаты. [Выбор ядра в VS Code](https://code.visualstudio.com/docs/datascience/jupyter-kernel-management)

Для браузера запусти `.\.venv\Scripts\jupyter-lab.exe` из корня проекта и открой тот же блокнот. Можно выставить `RECALCULATE = False` в первой ячейке, чтобы просмотреть сохранённый запуск.

## Что обновляется

- `document/results.tex` задаёт оформление таблиц, подписи к графикам и текст результатов. LaTeX читает данные таблиц и числовых выводов из CSV в `document/generated/`.
- Python сохраняет графики `pr-curve.svg` и `timing.svg`. Те же графики экспортируются в векторный PDF для подключения в pdfLaTeX.
- `document/generated/results.json` содержит метрики без округления, пороги, матрицы ошибок, пять замеров времени, метрики при трёх начальных состояниях, версии библиотек и SHA-256 файла данных и индексов выборок.
- PDF собирается отдельным шагом. После расчёта открой `document/research.tex` и запусти **LaTeX Workshop: Build LaTeX project**.

Чтобы обновить CSV и графики из сохранённых замеров, добавь `--export-only` к команде запуска `experiment/run.py`.

При проверке повторного запуска сравни контрольные суммы исходного файла и индексов трёх выборок. Метрики и количества ошибок при том же окружении должны воспроизводиться. Секунды зависят от фоновой нагрузки и процессора. Для сравнения времени используй значения из одного запуска.
