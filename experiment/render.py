"""Build the report tables and PR figure from one result."""


def decimal(value, digits=3):
    return f"{value:.{digits}f}".replace(".", "{,}")


def math(value, digits=3):
    return "$" + decimal(value, digits) + "$"


def latex_text(value):
    escapes = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
               "{": r"\{", "}": r"\}", "\\": r"\textbackslash{}",
               "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(escapes.get(char, char) for char in value)


def table(title, label, columns, headings, rows):
    def line(cells):
        return " & ".join(map(str, cells)) + r" \\"

    return "\n".join([
        r"\begin{table}[H]",
        rf"  \caption{{{title}}}",
        rf"  \label{{{label}}}",
        r"  \centering",
        rf"  \begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}{columns}@{{}}}}",
        r"    \toprule",
        "    " + line(headings),
        r"    \midrule",
        *["    " + line(row) for row in rows],
        r"    \bottomrule",
        r"  \end{tabular*}",
        r"\end{table}",
    ])


def pr_figure(results, prevalence):
    styles = [
        "blue!75!black,solid,mark=*",
        "red!80!black,densely dashed,mark=square*",
        "teal!80!black,dashdotted,mark=triangle*",
        "violet,dotted,mark=diamond*",
        "orange!75!black,solid,mark=o",
        "brown,densely dotted,mark=square",
        "cyan!60!black,dashed,mark=triangle",
        "magenta!75!black,solid,mark=x",
        "black,dashdotted,mark=+",
    ]
    lines = [
        r"\begin{figure}[H]",
        r"  \centering",
        r"  \begin{tikzpicture}",
        r"    \begin{axis}[width=0.94\textwidth,height=7.6cm,",
        r"      xmin=0,xmax=1,ymin=0,ymax=1,grid=major,",
        r"      xlabel={Полнота},ylabel={Точность},",
        r"      legend columns=3,legend cell align=left,",
        r"      legend style={at={(0.5,1.03)},anchor=south,font=\small,draw=none},",
        r"      tick label style={font=\small}]",
    ]
    for row, style in zip(results, styles):
        lines.append(rf"      \addplot[{style},thick,mark size=1.5pt,mark options={{solid}}] coordinates {{")
        lines.extend(f"        ({x:.10g},{y:.10g})" for x, y in row["pr_curve"])
        lines.extend(["      };", rf"      \addlegendentry{{{row['code']}}}"])
    lines.extend([
        rf"      \addplot[black,densely dashed] coordinates {{(0,{prevalence:.10g}) (1,{prevalence:.10g})}};",
        r"      \addlegendentry{Доля класса 1}",
        r"    \end{axis}",
        r"  \end{tikzpicture}",
        r"  \caption{Кривые точность--полнота на тестовой выборке}",
        r"  \label{fig:experiment-pr}",
        r"\end{figure}",
    ])
    return "\n".join(lines)


def time_figure(results):
    lines = [
        r"\begin{figure}[H]",
        r"  \centering",
        r"  \begin{tikzpicture}",
        r"    \begin{axis}[width=0.78\textwidth,height=5.8cm,",
        rf"      xmin=-0.45,xmax={len(results) - 0.55:.2f},ymode=log,grid=major,",
        "      xtick={" + ",".join(map(str, range(len(results)))) + "},"
        + "xticklabels={" + ",".join(row["code"] for row in results) + "},",
        r"      xlabel={Конфигурация},ylabel={Суммарное время, с}]",
        r"      \addplot[teal!80!black,only marks,mark=*] coordinates {",
    ]
    for i, row in enumerate(results):
        median = row["medians"]["total"]
        lines.append(f"        ({i},{median:.8g})")
    lines.extend([
        "      };",
        r"    \end{axis}",
        r"  \end{tikzpicture}",
        r"  \caption{Медианы суммарного времени подготовки и обучения}",
        r"  \label{fig:experiment-time}",
        r"\end{figure}",
    ])
    return "\n".join(lines)


def render_results(report):
    results = report["results"]
    counts = report["partitions"]
    test = counts["test"]
    prevalence = test["positive"] / (test["negative"] + test["positive"])
    environment = report["environment"]
    libraries = ", ".join(f"{name} {value}" for name, value in environment["libraries"].items())
    baseline = results[0]
    best_f1 = max(results, key=lambda row: row["f1"])
    best_ap = max(results, key=lambda row: row["ap"])
    best_pr_auc = max(results, key=lambda row: row["pr_auc"])
    best_precision = max(results, key=lambda row: row["precision"])
    best_recall = max(results, key=lambda row: (row["recall"], row["precision"]))
    fastest = min(results, key=lambda row: row["medians"]["total"])
    widest_gap = max(results, key=lambda row: row["ap_gap"])
    undersampling, smote = results[1:3]
    adasyn = results[5]
    ros, ctgan, tvae = results[6:]
    checksum = report["dataset_sha256"]

    split_rows = []
    for name, title in [
        ("train", "Обучение"), ("validation", "Валидация"), ("test", "Тест"),
    ]:
        negative, positive = counts[name]["negative"], counts[name]["positive"]
        total = negative + positive
        split_rows.append([title, negative, positive, total, math(100 * positive / total)])

    output = [
        "% Generated by experiment/run.py. Edit the generator instead.",
        r"\section{Условия и результаты исследования}",
        "Запуск выполнен на процессоре " + latex_text(environment["cpu"])
        + " в среде " + latex_text(environment["os"]) + " с Python "
        + environment["python"] + ". Использованы версии библиотек "
        + latex_text(libraries) + ". Для вычислений установлен один поток. "
        + f"Начальное состояние генератора равно {report['seed']}.",
        r"Численности классов приведены в таблице~\ref{tab:experiment-split}. "
        + r"Одна найденная мошенническая операция меняет полноту на "
        + math(100 / test["positive"], 2) + " процентного пункта.",
        table(
            "Распределение классов после разбиения", "tab:experiment-split", "lrrrr",
            ["Выборка", "Класс 0", "Класс 1", "Всего", r"Класс 1, \%"], split_rows,
        ),
        r"В таблице~\ref{tab:experiment-quality} приведены показатели на общем тесте. "
        + "Порог каждого метода зафиксирован по валидационной выборке. "
        + r"Пороги в таблице округлены, исходные значения сохранены в \texttt{results.json}. "
        + r"На рисунке~\ref{fig:experiment-pr} показаны PR-кривые. Горизонтальная линия "
        + "соответствует фактической доле положительного класса на тесте.",
        table(
            "Результаты классификации на тестовой выборке", "tab:experiment-quality", "lrrrrrr",
            ["Метод", "Порог", "Precision", "Recall", r"$F_1$", "PR-AUC", "AP"],
            [
                [row["code"], math(row["threshold"], 9)]
                + [math(row[key]) for key in ("precision", "recall", "f1", "pr_auc", "ap")]
                for row in results
            ],
        ),
        pr_figure(results, prevalence),
        r"Дополнительные показатели приведены в таблице~\ref{tab:experiment-extra}. "
        + "FPR и MCC рассчитаны при том же пороге, ROC-AUC --- по оценкам модели.",
        table(
            "Дополнительные показатели на тестовой выборке", "tab:experiment-extra", "lrrr",
            ["Метод", r"FPR, \%", "MCC", "ROC-AUC"],
            [[row["code"], math(100 * row["fpr"], 4), math(row["mcc"]), math(row["roc_auc"])]
             for row in results],
        ),
        r"В таблице~\ref{tab:experiment-errors} приведены все элементы матриц ошибок. "
        + f"Базовый вариант К0 обнаружил {baseline['tp']} из {test['positive']} "
        + f"мошеннических операций при {baseline['fp']} ложных срабатываниях. "
        + f"Наибольшая полнота получена у {best_recall['code']}. "
        + f"Ему соответствуют {best_recall['tp']} обнаруженных операций "
        + f"и {best_recall['fp']} ложных срабатываний. "
        + f"Максимальное значение $F_1$ составило {math(best_f1['f1'])} "
        + f"у {best_f1['code']}. Наибольшую точность показал {best_precision['code']} "
        + f"({math(best_precision['precision'])} при {best_precision['fp']} ложных срабатываниях).",
        table(
            "Элементы матриц ошибок на тестовой выборке", "tab:experiment-errors", "lrrrr",
            ["Метод", "TP", "FP", "FN", "TN"],
            [[row["code"]] + [row[key] for key in ("tp", "fp", "fn", "tn")] for row in results],
        ),
        f"Максимальная PR-AUC получена у {best_pr_auc['code']} "
        + f"({math(best_pr_auc['pr_auc'])}), максимальная AP --- у {best_ap['code']} "
        + f"({math(best_ap['ap'])}). Эти показатели обобщают ранжирование по разным правилам. "
        + f"Для SMOTE значение $F_1$ составило {math(smote['f1'])} при AP {math(smote['ap'])}. "
        + f"Для базовой модели эти значения составили {math(baseline['f1'])} "
        + f"и {math(baseline['ap'])} соответственно. Это позволяет оценивать "
        + "выбранную рабочую точку и всю кривую отдельно.",
        f"При той же целевой пропорции ADASYN дал точность {math(adasyn['precision'])}, "
        + f"полноту {math(adasyn['recall'])} и $F_1={decimal(adasyn['f1'])}$. "
        + f"Для SMOTE соответствующие значения составили {math(smote['precision'])}, "
        + f"{math(smote['recall'])} и {math(smote['f1'])}. "
        + f"Число ложных срабатываний составило {adasyn['fp']} у ADASYN "
        + f"и {smote['fp']} у SMOTE.",
        f"При одинаковом целевом соотношении классов F1 для ROS, CTGAN и TVAE "
        + f"составил соответственно {math(ros['f1'])}, {math(ctgan['f1'])} "
        + f"и {math(tvae['f1'])}. Их медианы времени подготовки составили "
        + f"{math(ros['medians']['preparation'], 4)}, "
        + f"{math(ctgan['medians']['preparation'], 4)} и "
        + f"{math(tvae['medians']['preparation'], 4)}~с.",
        r"В таблице~\ref{tab:experiment-time} показаны медианы времени подготовки и обучения. "
        + "Суммарное время вычислено в каждом повторе, затем взята его медиана. "
        + f"Наименьшая медиана суммарного времени получена у {fastest['code']} "
        + f"и составила {math(fastest['medians']['total'], 4)}~с. "
        + r"На рисунке~\ref{fig:experiment-time} ось времени логарифмическая. "
        + r"Численности после подготовки даны в таблице~\ref{tab:experiment-training}. "
        + "Для К4 показана подвыборка одного дерева. Её формирование входит во время обучения. "
        + f"При одинаковой целевой пропорции RUS передал классификатору "
        + f"{undersampling['training_negative'] + undersampling['training_positive']} объектов, "
        + f"а SMOTE --- {smote['training_negative'] + smote['training_positive']}.",
        table(
            "Время подготовки и обучения, с", "tab:experiment-time", "lrrr",
            ["Метод", "Подготовка", "Обучение", "Сумма"],
            [
                [row["code"]] + [math(row["medians"][key], 4) for key in ("preparation", "fit", "total")]
                for row in results
            ],
        ),
        table(
            "Размеры выборок, передаваемых на обучение", "tab:experiment-training", "lrr",
            ["Метод", "Класс 0", "Класс 1"],
            [[row["code"], row["training_negative"], row["training_positive"]] for row in results],
        ),
        time_figure(results),
        r"В таблице~\ref{tab:experiment-gap} сравнивается AP на исходной "
        + "обучающей и валидационной выборках. "
        + f"Наибольшая разность получена у {widest_gap['code']} и составила "
        + math(widest_gap["ap_gap"]) + ". На разность влияют как обобщающая способность, "
        + "так и состав выборок. Для проверки чувствительности к случайной "
        + "инициализации приведены также значения $F_1$ при двух дополнительных "
        + "начальных состояниях. Разбиение сохранялось, порог заново выбирался на валидации.",
        table(
            "Разрыв AP и чувствительность к инициализации", "tab:experiment-gap", "lrrrrr",
            ["Метод", r"$\mathrm{AP}_{\text{обуч}}$", r"$\mathrm{AP}_{\text{вал}}$", "Разность",
             r"$F_1$ (43)", r"$F_1$ (44)"],
            [[row["code"]] + [math(row[key]) for key in ("ap_train", "ap_validation", "ap_gap")]
             + [math(row["seed_checks"][seed]["f1"]) for seed in ("43", "44")] for row in results],
        ),
        r"\newcommand{\ExperimentConclusion}{%"
        + "\n"
        + f"На выбранном разбиении наибольшее значение $F_1$ показал {best_f1['code']} "
        + f"({math(best_f1['f1'])}), наибольшее AP --- {best_ap['code']} ({math(best_ap['ap'])}). "
        + f"Меньше всего времени на подготовку и обучение потребовал {fastest['code']} "
        + f"(медиана {math(fastest['medians']['total'], 4)}~с)."
        + "}",
        r"\newcommand{\ExperimentDatasetHash}{\texttt{"
        + checksum[:32] + r"}\allowbreak\texttt{" + checksum[32:] + "}}",
    ]
    return "\n\n".join(output) + "\n"
