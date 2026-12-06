"""Non-interactive figures; no global backend changes and no mutation of the project."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib import colormaps
from ..spectrum import amplitude_spectrum

COLORS = ["#146878", "#bf522b", "#9669aa"]


def _fig(rows, cols, size):
    fig = Figure(figsize=size, layout="constrained")
    axs = fig.subplots(rows, cols, squeeze=False)
    return fig, axs


def _save(f, path):
    f.savefig(path, dpi=135, facecolor="white")
    f.clear()


def band_plot(path, src, bands, c, targets):
    m = src.meta
    unit = "м/с²" if m["raw_unit"] == "m/s²" else "ед. канала"
    fig, ax = _fig(2, 2, (11.5, 6.3))
    ax = ax.ravel()
    fs = c["fs"]
    for ((lo, hi), b), col in zip(bands.items(), COLORS, strict=False):
        name = f"{lo / 1000:g}–{hi / 1000:g} кГц"
        i = int(0.3 * fs)
        j = i + int(0.012 * fs)
        t = np.arange(i, j) / fs * 1000
        ax[0].plot(t, b["filtered"][i:j], c=col, lw=0.8, alpha=0.85, label=name)
        f, a = amplitude_spectrum(b["filtered"], fs, c["fft_window"])
        ok = f <= 11200
        # Max per display column only. Exported spectra retain native bins.
        g = np.array_split(np.flatnonzero(ok), min(1600, ok.sum()))
        pk = [s[np.argmax(a[s])] for s in g]
        ax[1].plot(f[pk] / 1000, a[pk], c=col, lw=0.75, alpha=0.85)
        ax[2].plot(t, b["env"][i:j], c=col, lw=0.9)
        ok = (b["f"] >= 3) & (b["f"] <= 320)
        ax[3].plot(b["f"][ok], b["env_a"][ok], c=col, lw=0.8)
    if targets:
        for i, k in enumerate(("BPFO", "BPFI")):
            for h in (1, 2, 3):
                ax[3].axvline(
                    h * targets[k],
                    color=("#526768", "#8a78aa")[i],
                    lw=0.8,
                    ls=("--", ":")[i],
                    label=k if h == 1 else None,
                )
        ax[3].legend(fontsize=8, frameon=False)
    ax[0].legend(frameon=False, ncol=2, fontsize=9)
    for a, title, x, y in zip(
        ax,
        [
            "Фильтрованная вибрация",
            "FFT записи (максимумы для отрисовки)",
            "Огибающая |аналитического сигнала|",
            "FFT огибающей записи",
        ],
        ["Время, мс", "Частота, кГц", "Время, мс", "Частота, Гц"],
        [unit, "Амплитуда, " + unit, unit, "Амплитуда, " + unit],
    ):
        a.set(title=title, xlabel=x, ylabel=y)
        a.grid(alpha=0.18)
    fig.suptitle(
        f"{m['source_file']}  •  {m['class_name']}  •  {fs / 1000:g} кГц  •  до z",
        fontsize=13,
    )
    _save(fig, path / (m["recording_id"] + "_bands.png"))


def summary_plots(path, pairs, empirical, buf, rows, axes, peaks, c):
    mats = [s for _, s in pairs if s.t is not None]
    if mats:
        fig, ax = _fig(2, 1, (10, 6))
        for s in mats:
            i = np.unique(np.linspace(0, len(s.t) - 1, 2500, dtype=int))
            e = (s.t[i] - s.t[0]) * s.meta["fs_in"] - i
            a = ax[0 if s.meta["qc_status"].startswith("accepted") else 1, 0]
            a.plot(s.t[i], e, label=s.meta["recording_id"].split("F10_")[-1], lw=0.9)
        for a, label in zip(
            ax[:, 0],
            [
                "Допущены: остаток относительно модели 64 кГц",
                "Удержаны: накопленное расхождение",
            ],
        ):
            a.set(
                xlabel="Время по MAT, с (единица выведена)",
                ylabel="Отклонение, отсчёты",
                title=label,
            )
            a.set_yscale("symlog", linthresh=0.25)
            a.legend(ncol=4, fontsize=8)
            a.grid(alpha=0.2)
        _save(fig, path / "paderborn_time.png")
    valid = [s for _, s in pairs if s.meta["recording_id"] in empirical]
    fig, ax = _fig(len(valid), 2, (10.6, max(5, 1.43 * len(valid))))
    for s, aa in zip(valid, ax):
        rid = s.meta["recording_id"]
        label = rid.split("F10_")[-1]
        unit = "м/с²" if s.meta["source_dataset"] == "TeacherExcel" else "ед. канала"
        x = s.x[s.meta["selected_i0"] : s.meta["selected_i1"]]
        fs = s.meta["fs_in"]
        i = int(0.1 * fs)
        v = x[i : i + int(0.014 * fs)]
        aa[0].plot(np.arange(len(v)) / fs * 1000 + 100, v, c=COLORS[0], lw=0.75)
        aa[0].set_ylabel(label + "\n" + unit, fontsize=8)
        b = empirical[rid]
        mask = (b["f"] >= 5) & (b["f"] <= 320)
        aa[1].plot(
            b["f"][mask], b["env_a"][mask] / b["filtered"].std(), c=COLORS[1], lw=0.7
        )
        aa[1].set_ylabel(s.meta["class_name"], fontsize=8)
    ax[0, 0].set_title("Исходные вибрации • 14 мс")
    ax[0, 1].set_title("Огибающая всей записи • амплитуда / СКО фильтр.")
    ax[-1, 0].set_xlabel("Время, мс")
    ax[-1, 1].set_xlabel("Частота модуляции, Гц")
    fig.suptitle(
        "Классы и стенды • шкалы строк индивидуальны; одинаковые пики не предполагаются"
    )
    _save(fig, path / "classes.png")
    if "spectrograms" in buf:
        picks = [
            next(
                i
                for i, r in enumerate(rows)
                if r["recording_id"] == s.meta["recording_id"]
            )
            for s in valid
        ]
        fig, axs = _fig(
            (len(picks) + 1) // 2, 2, (10.4, 2.2 * ((len(picks) + 1) // 2) + 0.55)
        )
        for a, k in zip(axs.flat, picks):
            im = a.pcolormesh(
                axes["stft_seconds"],
                axes["stft_hz"] / 1000,
                buf["spectrograms"][k],
                shading="auto",
                cmap="viridis",
            )
            a.set(
                title=rows[k]["recording_id"] + " • " + rows[k]["class_name"],
                xlabel="Центр кадра, с",
                ylabel="кГц",
            )
            fig.colorbar(
                im,
                ax=a,
                pad=0.01,
                label="ампл. z"
                if not c["stft"]["log_db"] and c["stft"]["scale"] == "amplitude"
                else c["stft"]["scale"] + (" dB" if c["stft"]["log_db"] else ""),
            )
        for a in list(axs.flat)[len(picks) :]:
            a.axis("off")
        fig.suptitle(
            "Первое секундное окно каждой записи • индивидуальные цветовые шкалы"
        )
        _save(fig, path / "spectrograms.png")
    r = rows[0]
    fs = c["fs"]
    b = empirical[r["recording_id"]]["filtered"]
    fig, aa = _fig(2, 1, (9.8, 4.7))
    aa[0, 0].plot(np.arange(0, len(b), 9) / fs, b[::9], lw=0.45, c=COLORS[0])
    aa[0, 0].set(
        title=r["recording_id"]
        + " • фильтрованная запись; прорежено только для рисунка",
        ylabel="м/с²" if r["raw_unit"] == "m/s²" else "ед. канала",
    )
    these = [x for x in rows if x["recording_id"] == r["recording_id"]]
    for k, x in enumerate(these):
        aa[1, 0].barh(
            k,
            x["stop_s"] - x["start_s"],
            left=x["start_s"],
            color=COLORS[k % 2],
            height=0.62,
        )
    aa[1, 0].set(ylabel="Номер окна (с 0)", xlabel="Время, с", yticks=range(len(these)))
    for a in aa[:, 0]:
        a.set_xlim(0, len(b) / fs)
    _save(fig, path / "windows.png")
    if peaks:
        fig, aa = _fig(1, 2, (10.8, 3.8))
        import pandas as pd

        p = pd.DataFrame(peaks)
        for ax, ((lo, hi), g) in zip(
            aa.flat, p[p.feature == "BPFO"].groupby(["low", "high"], sort=False)
        ):
            for k, (rid, rr) in enumerate(g.groupby("recording_id", sort=False)):
                y = rr.strongest_ratio.to_numpy(dtype=float)
                ax.plot(
                    rr.harmonic,
                    y,
                    marker="o",
                    label=rid.split("F10_")[-1],
                    lw=1,
                    c=colormaps["tab10"](k),
                )
            ax.axhline(c["peak_rule"]["ratio_threshold"], color="#666", ls="--", lw=0.8)
            ax.set(
                yscale="log",
                title=f"{lo / 1000:g}–{hi / 1000:g} кГц",
                xlabel="Гармоника BPFO",
                ylabel="Пик / локальная медиана",
                xticks=[1, 2, 3],
            )
            ax.legend(fontsize=8, ncol=2)
            ax.grid(alpha=0.2)
        fig.suptitle(
            "Сильнейший локальный максимум в ±1,5 Гц • пунктир: рабочий порог 3"
        )
        _save(fig, path / "contrast.png")
    fig, aa = _fig(1, 1, (10, 3.4))
    a = aa[0, 0]
    a.axis("off")
    labels = [
        ("Строка i", 0.05, 0.72),
        ("segment_id  ·  запись  ·  [начало, конец)  ·  класс  ·  SHA-256", 0.55, 0.72),
        ("Вибрация z", 0.13, 0.19),
        ("FFT z", 0.38, 0.19),
        ("FFT огибающей / σ", 0.63, 0.19),
        ("STFT z", 0.87, 0.19),
    ]
    for txt, x, y in labels:
        a.text(
            x,
            y,
            txt,
            transform=a.transAxes,
            ha="center",
            va="center",
            fontsize=11,
            bbox=dict(boxstyle="round,pad=.45", fc="#e9f4f3", ec="#176979"),
        )
    for x in (0.13, 0.38, 0.63, 0.87):
        a.annotate(
            "",
            xy=(x, 0.30),
            xytext=(0.55, 0.61),
            xycoords="axes fraction",
            arrowprops=dict(arrowstyle="->", color="#668282"),
        )
    a.set_title("Одна измеренная секунда — одна строка в каждом представлении")
    _save(fig, path / "structure.png")
