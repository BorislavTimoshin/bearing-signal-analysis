"""Plots are generated from arrays; source amplitudes have unconfirmed units."""

import numpy as np
from matplotlib.figure import Figure
from scipy import signal as sp
from .pilot_dsp import filter_sections, windows
from .spectrum import amplitude_spectrum


def line(ax, x, y, name, xlabel, ylabel):
    ax.plot(x, y, label=name, lw=0.8, alpha=0.85)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(True, alpha=0.18)


def responses(cfg, out):
    fig = Figure(figsize=(10, 4), layout="constrained")
    for fs, ax in zip(
        cfg["rates"], fig.subplots(1, len(cfg["rates"]), squeeze=False)[0], strict=True
    ):
        for band in cfg["bands"]:
            f, h = sp.freqz_sos(
                filter_sections(fs, band, cfg["order"]), worN=8192, fs=fs
            )
            db = 20 * np.log10(np.maximum(abs(h), 1e-12))
            for k, style in [(1, "--"), (2, "-")]:
                ax.plot(
                    f / 1000,
                    k * db,
                    style,
                    label=f"{band[0] / 1000:g}–10 кГц, {k} проход(а)",
                )
        ax.set(
            title=f"Частота {fs} Гц",
            xlabel="Частота, кГц",
            ylabel="Усиление, дБ",
            ylim=(-100, 3),
        )
        ax.grid(alpha=0.22)
        ax.legend(fontsize=8)
    fig.savefig(out / "response.png", dpi=145)


def plots(out, rid, cfg, d):
    fig = Figure(figsize=(13, 13), layout="constrained")
    axs = fig.subplots(4, 2).ravel()
    f0 = cfg["source_hz"]
    fs = cfg["fs"]
    v = d["rates"][fs, cfg["base_method"]]
    for k, x in d["trends"].items():
        line(
            axs[0],
            np.arange(len(x))[::128] / f0,
            x[::128],
            k,
            "Время, с",
            "Амплитуда, исх. шкала",
        )
        f, a = amplitude_spectrum(x, f0)
        line(axs[1], f[:81], a[:81], k, "Частота, Гц", "Амплитуда без DC")
    axs[0].set_title("Сигнал и detrend (прорежен только рисунок)")
    axs[1].set_title("Низкие частоты; DC указан в таблице detrend")
    for (rate, m), x in d["rates"].items():
        f, a = amplitude_spectrum(x, rate)
        ix = (f >= 0) & (f <= 15000)
        # Max per 25 Hz for display only (numerics use full resolution).
        length = int(np.count_nonzero(ix) // 100) * 100
        line(
            axs[2],
            f[:length:100] / 1000,
            a[:length].reshape(-1, 100).max(axis=1),
            f"{rate} {m}",
            "Частота, кГц",
            "Амплитуда, исх. шкала",
        )
    f, a = amplitude_spectrum(d["trends"]["constant"], f0)
    line(
        axs[2],
        f[:60000:100] / 1000,
        a[:60000].reshape(-1, 100).max(1),
        "64000 исходный",
        "Частота, кГц",
        "Амплитуда, исх. шкала",
    )
    axs[2].set_title("Ресемплинг: максимум в каждой полосе 25 Гц")
    sl = slice(int(fs * 0.51), int(fs * 0.516))
    ts = np.arange(len(v))[sl] / fs
    line(axs[3], ts, v[sl], "до фильтра", "Время, с", "Амплитуда, исх. шкала")
    for b, w in d["bands"].items():
        tag = f"{b[0]}–{b[1]} Гц"
        line(axs[3], ts, w[sl], tag, "Время, с", "Амплитуда, исх. шкала")
        f, a = amplitude_spectrum(w, fs)
        n = (len(f) // 100) * 100
        line(
            axs[4],
            f[:n:100] / 1000,
            a[:n].reshape(-1, 100).max(1),
            tag,
            "Частота, кГц",
            "Амплитуда, исх. шкала",
        )
        env, f, a = d["envelopes"][b]
        line(axs[5], ts, env[sl], tag, "Время, с", "Модуль аналитического сигнала")
        mask = f <= 500
        line(
            axs[6],
            f[mask],
            a[mask],
            tag,
            "Частота модуляции, Гц",
            "Амплитуда, исх. шкала",
        )
    f, a = amplitude_spectrum(v, fs)
    n = (len(f) // 100) * 100
    line(
        axs[4],
        f[:n:100] / 1000,
        a[:n].reshape(-1, 100).max(1),
        "до фильтра",
        "Частота, кГц",
        "Амплитуда, исх. шкала",
    )
    if "BPFO" in d["targets"]:
        for h in range(1, 4):
            axs[6].axvline(
                h * d["targets"]["BPFO"],
                ls=":",
                color=".35",
                label="расчёт BPFO × 1,2,3" if h == 1 else None,
            )
    starts, ws = windows(d["z"], cfg["window_size"], cfg["overlap_ratio"])
    line(
        axs[7], starts / fs, ws.std(1), "z полной записи", "Начало окна, с", "СКО окна"
    )
    axs[7].axhline(1, color="C1", ls="--", label="z каждого окна")
    for ax, title in zip(
        axs[3:],
        [
            "Один временной участок",
            "Спектр до и после фильтра",
            "Огибающие на выбранном участке",
            "Спектр огибающей по всей записи, Δf = 0,25 Гц",
            "Нормировка и окна",
        ],
        strict=True,
    ):
        ax.set_title(title)
    for ax in axs:
        ax.legend(fontsize=8)
    fig.suptitle(rid, fontsize=15)
    fig.savefig(out / (rid + ".png"), dpi=130)


def comparison(out, data):
    maxima = max(float(a.max()) for pair in data.values() for f, a in pair.values())
    fig = Figure(figsize=(11, 8), layout="constrained")
    for (rid, pair), ax in zip(data.items(), fig.subplots(2, 2).flat, strict=True):
        for band, (f, a) in pair.items():
            line(
                ax,
                f,
                a,
                f"{band[0]}–{band[1]} Гц",
                "Частота модуляции, Гц",
                "Амплитуда, исх. шкала",
            )
        ax.set(
            title=rid + " · " + ("Outer Race" if "_KA" in rid else "Healthy"),
            ylim=(0, 1.04 * maxima),
        )
        ax.legend()
    fig.suptitle("Огибающая за 4 секунды: единый масштаб, до z-нормировки")
    fig.savefig(out / "envelopes_compare.png", dpi=150)
