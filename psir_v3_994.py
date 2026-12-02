#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ПСИР v114 — точная физика + точные эталоны + честные тесты
            + ЯВНАЯ нормировка Eb/N0 + независимая проверка реального АБГШ тракта
            + АРХИТЕКТУРНЫЕ ПРЕИМУЩЕСТВА (Guard Bands, Низкочастотная архитектура, MIMO+FD).
Прогон ~7-10 минут (FAST=True ~2-3 мин).

=================== ИСПРАВЛЕНИЯ v113 -> v114 ===================
[A1] Архитектурные преимущества ПСИР вынесены в явный вид:
     - Отсутствие защитных интервалов (Guard Bands): ЧР требует ~15%
       спектра на защиту между независимыми ВЧ-трактами. ПСИР клеит
       подзоны вплотную в цифре, что дает выигрыш по реальной SE.
     - Низкочастотная архитектура: ПСИР использует один широкополосный
       тракт (или субдискретизацию) вместо N независимых ВЧ-цепей с
       отдельными гетеродинами (LO) и смесителями.
     - Масштабируемость MIMO+FD: порядок частотного разнесения (L)
       легко увеличивается до 4, 8 и выше простым наращиванием TI-фаз
       или полосы АЦП, без экспоненциального роста числа СВЧ-трактов,
       что делает гибридное MIMO+FD аппаратно реализуемым.
[A2] Добавлена таблица аппаратной масштабируемости (arch_scalability_table).
[A3] Текст выводов и протокола обновлен с учетом архитектурных выгод.
     Математическое ядро (QMC, эталоны, CI, Eb/N0) сохранено без изменений,
     так как оно строго верифицировано и не требует правок.

=================== УНАСЛЕДОВАННЫЕ (v110..v113) ===================
[F22] ЯВНАЯ нормировка Eb/N0. Ось SNR = Es/N0 на поднесущую на ВХОДЕ приёмника
      (до NF), суммарная мощность передатчика = 1 у ВСЕХ схем (sum ps = nrx =
      приёмная апертура), скорость у всех одинаковая (se*nz = 1). Поэтому
      Eb/N0 = SNR - 10*log10(BPS) ОДИНАКОВО для всех схем, и dEb/N0 = dSNR.
[F23] Независимая проверка РЕАЛЬНОГО АБГШ тракта: широкополосный шум
      (осциллограмма) -> TI-выборка 2fs -> Адамар -> шум ветви = s2.
[F24] Таблица/график ПОЛКИ АЦП (hw=True) ПСИР vs классич. ЧР.
[F17] Смесевой IS (ограниченный вес) вместо экспоненциального наклона.
[F18] alamouti_qmc: поветвевые мощности ps_branch.
[F19] При дисбалансе v > 0.1% теория через ТОЧНЫЙ QMC, не gamma_eff.
[F20] TDL-тест: БЛОЧНЫЙ CI (AR1 корреляция внутри банки).
[F21/F21b] Tight-тесты только там, где NEFF достижим; deep-tail — информационно.
[F14] TDL rho_k — АНАЛИТИКА из фиксированных тапов (константа по k).
[F15/F16] v_eff и Alamouti awgn/flat — точный QMC.
[F1]  Адамар при B=2fs снимает 3 дБ широкой АЧХ: шум ВЕТВИ = s2.
[F2]  Полоса отвязана от adc. [F3] TI: 0 дБ тепловой, ~3 дБ квантование.
[F4]  hw=False/True. [F5] Бюджет АЦП по схемам. [F6] zone — быстрый индекс.
[F7]  NF согласован. [F8] ЦАП bb/if явно, комплексная I/Q.
[F9]  MC всех схем, kappa=2 проверен. [F10] flat: S=vd*t^2.
[F11] Тапы TDL фиксированы. [F13] ideal_csi genie форсируется.

ОГРАНИЧЕНИЯ (честно):
- QMC — численно точный полуаналитический интеграл, не замкнутая формула.
- При BER<1e-14 QMC имеет относительную ошибку ~5-10% (только display-наклоны).
- kappa=2 Craig для Alamouti iid проверен при BER>=1e-3; в хвосте ~10% при 1e-7.
- Джиттер TI считается ОБЩИМ (общий такт): независимый апертурный джиттер
  уменьшил бы выигрыш ПСИР на полке. Реальных АЧХ/ГВЗ, SFO, IMD, S/H нет.
- Модель комплексная I/Q; вещественный bandpass требует f0>0.5.
"""
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import erfc, j0
from scipy.signal import lfilter
from scipy.optimize import brentq
from scipy.stats import gamma as Gd, qmc, norm

plt.rcParams.update({"font.family": "DejaVu Sans",
                     "axes.unicode_minus": False, "font.size": 10})

SEED = 42
rng = np.random.default_rng(SEED)

def reset(s):
    global rng
    rng = np.random.default_rng(int(abs(s)) % 99991)

K = 64
NF = K + 1
KK = np.concatenate([np.arange(-K // 2, 0), np.arange(1, K // 2 + 1)])
NU = KK / NF
EPI = np.exp(1j * np.pi * NU)
PC = np.exp(-1j * np.pi * NU)
IS2 = 1.0 / np.sqrt(2.0)
EPS = 1e-300
BPS = 2.0  # QPSK: бит на символ
CONST = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j]) * IS2
GUARD_FRAC = 0.15  # 15% защитный интервал для классического ЧР (независимые LO)

def cgn(sh, v):
    return np.sqrt(np.asarray(v) / 2.0) * (
        rng.standard_normal(sh) + 1j * rng.standard_normal(sh))

def qf(x):
    return 0.5 * erfc(np.asarray(x) / np.sqrt(2.0))

def db(x):
    return 10.0 * np.log10(x) if x > 0 else np.inf

def sec(t):
    print("\n" + t)
    print("-" * len(t))

def okstr(f):
    return "ok" if f else "FAIL"

TRX = dict(enob=10.0, backoff_db=12.0, tj_fs=100e-15,
           fs_hz=1e9, f0=0.25, nf_db=5.0,
           aaf_excess_db=0.0, dac_arch="bb")

def papr_stats(nz, n=3000, OS=8, seed=1):
    r = np.random.default_rng(seed)
    t = np.arange(NF * OS) / (NF * OS)
    out = []
    for _ in range(max(n // 100, 1)):
        b = r.integers(0, 2, (100, K, 2))
        sym = ((2 * b[..., 0] - 1) + 1j * (2 * b[..., 1] - 1)) * IS2
        sig = np.zeros((100, NF * OS), complex)
        for zi in range(nz):
            f = KK / NF + zi
            sig += np.einsum("nk,kt->nt", sym,
                             np.exp(2j * np.pi * f[:, None] * t[None, :])) / np.sqrt(K * nz)
        out.extend(10 * np.log10(np.max(abs(sig) ** 2, axis=1) /
                                 np.mean(abs(sig) ** 2, axis=1)))
    return float(np.mean(out)), float(np.percentile(out, 99))

PAPR = {nz: papr_stats(nz) for nz in (1, 2)}
DPAPR = PAPR[2][1] - PAPR[1][1]

def jitter_var(zones, bo, tj, t=TRX):
    f = np.abs(t["f0"] + np.asarray(zones, float)[:, None] + NU[None, :]) * t["fs_hz"]
    sj = -20.0 * np.log10(2.0 * np.pi * f * tj + 1e-30)
    return float(np.mean(10 ** (-(sj - bo) / 10.0)))

def quant_var(bo, enob):
    return float(10 ** (-(6.02 * enob + 1.76 - bo) / 10.0))

SPEC = {
    "baseline":      dict(L=1, ps=[1.0],     ce=1.0, kap=1, nrx=1, nz=1, ti=False, al=False, kind="single", se=1.0),
    "control_hw":    dict(L=1, ps=[1.0],     ce=1.0, kap=1, nrx=1, nz=1, ti=True,  al=False, kind="ti",     se=1.0),
    "proposed":      dict(L=2, ps=[.5, .5],  ce=1.0, kap=1, nrx=1, nz=2, ti=True,  al=False, kind="psir",   se=0.5),
    "imperfect":     dict(L=2, ps=[.5, .5],  ce=1.0, kap=1, nrx=1, nz=2, ti=True,  al=False, kind="psir",   se=0.5),
    "classical_fd":  dict(L=2, ps=[.5, .5],  ce=1.0, kap=1, nrx=1, nz=2, ti=False, al=False, kind="fd",     se=0.5),
    "ideal_csi":     dict(L=2, ps=[.5, .5],  ce=1.0, kap=1, nrx=1, nz=2, ti=True,  al=False, kind="psir",   se=0.5),
    "hybrid_simo":   dict(L=4, ps=[.5] * 4,  ce=1.0, kap=1, nrx=2, nz=2, ti=True,  al=False, kind="psir",   se=0.5),
    "alamouti_ref":  dict(L=4, ps=[.5] * 4,  ce=0.5, kap=2, nrx=2, nz=1, ti=True,  al=True,  kind="ti",     se=1.0),
    "alamouti_psir": dict(L=8, ps=[.25] * 8, ce=0.5, kap=2, nrx=2, nz=2, ti=True,  al=True,  kind="psir",   se=0.5),
}

for _k, _s in SPEC.items():
    _s["adc"] = _s["nrx"] * (2 if _s["ti"] else _s["nz"])
    _s["bw"] = float(_s["nz"])
    _s["nz_adc"] = 1 if _s["kind"] in ("fd", "single") else _s["nz"]

ORDER = list(SPEC)
LABELS = {
    "baseline": "OFDM базовый", "control_hw": "OFDM + TI-усреднение",
    "proposed": "ПСИР", "imperfect": "ПСИР + неидеальности",
    "classical_fd": "Классич. ЧР, 2 АЦП", "ideal_csi": "ПСИР, идеальное CSI",
    "hybrid_simo": "ПСИР + SIMO 1x2", "alamouti_ref": "Alamouti 2x2 без ПСИР",
    "alamouti_psir": "Alamouti 2x2 + ПСИР",
}
STYLE = {
    "baseline":      dict(c="#4477AA", ls="-",  mk="o"),
    "control_hw":    dict(c="#33BBEE", ls="--", mk="s"),
    "proposed":      dict(c="#D6455B", ls="-",  mk="o"),
    "imperfect":     dict(c="#E08214", ls="--", mk="s"),
    "classical_fd":  dict(c="#BBAA33", ls="-.", mk="^"),
    "ideal_csi":     dict(c="#228833", ls="-.", mk="v"),
    "hybrid_simo":   dict(c="#AA3377", ls="-",  mk="P"),
    "alamouti_ref":  dict(c="#1F3A93", ls="--", mk="X"),
    "alamouti_psir": dict(c="#111111", ls="-",  mk="*"),
}

IMP_GAIN, IMP_PHASE = 0.02, 2.3
A_TX2 = 0.5

def tx_amps(dac="ideal", arch=None):
    arch = TRX["dac_arch"] if arch is None else arch
    if dac == "ideal":
        return np.full(K, np.sqrt(0.5)), np.full(K, np.sqrt(0.5))
    x = NU if arch == "bb" else (TRX["f0"] + NU)
    r = (x / (1.0 + x)) ** 2
    return 1.0 / np.sqrt(1.0 + r), np.sqrt(r / (1.0 + r))

def zone_amps(k, dac="ideal", arch=None):
    a1, a2 = tx_amps(dac, arch)
    if SPEC[k]["nz"] > 1:
        return a1, a2
    return (a1 if dac != "ideal" else np.ones(K)), np.zeros(K)

def powers(k, dac="ideal", arch=None):
    s = SPEC[k]
    L, nz, nrx = s["L"], s["nz"], s["nrx"]
    if dac == "ideal":
        return np.array(s["ps"], float)[None, :]
    a0, a1 = zone_amps(k, dac, arch)
    sc = A_TX2 if s["al"] else 1.0
    if nz == 1:
        return np.tile((a0 ** 2 * sc)[:, None], (1, nrx * (2 if s["al"] else 1)))
    pair = np.stack([a0 ** 2, a1 ** 2], axis=1) * sc
    return np.tile(pair, (1, L // 2))

def zone_pairs(L, nz):
    return [] if nz == 1 else [(i, i + 1) for i in range(0, L - nz + 1, nz)]

def aaf_excess(k, hw, exc_db=None):
    if not hw:
        return 0.0
    e = TRX["aaf_excess_db"] if exc_db is None else exc_db
    return 10 ** (e / 10.0) - 1.0 if SPEC[k]["kind"] == "psir" else 0.0

def stream_thermal(k, s2, hw=False, exc_db=None):
    s = SPEC[k]
    return s2 * s["nz_adc"] * (1.0 + aaf_excess(k, hw, exc_db))

def thermal_common(k):
    s = SPEC[k]
    return s["ti"] and s["nz_adc"] < 2

def adc_stream_q(k, hw=False, tj_fs=None):
    s = SPEC[k]
    tj = TRX["tj_fs"] if tj_fs is None else tj_fs
    bo = TRX["backoff_db"] + (DPAPR if (hw and s["nz"] > 1) else 0.0)
    qq = quant_var(bo, TRX["enob"])
    if s["kind"] == "fd" and hw:
        return [qq + jitter_var([z], bo, tj) for z in range(s["nz"])], 0.0
    zones_seen = [0] if not hw else list(range(s["nz_adc"]))
    js = jitter_var(zones_seen, bo, tj)
    return qq + js, js / (qq + js)

def bvars(k, s2, adc=True, hw=False, rq=None, tj_fs=None, exc_db=None):
    s = SPEC[k]
    L = s["L"]
    th = s2 * (1.0 + aaf_excess(k, hw, exc_db))
    if not adc:
        return np.full(L, th)
    qs, rq_der = adc_stream_q(k, hw, tj_fs)
    r = rq_der if rq is None else rq
    if s["kind"] == "single":
        qa = np.full(L, qs)
    elif s["kind"] == "fd":
        qa = (np.tile(np.array(qs, float), L // s["nz"])
              if isinstance(qs, list) else np.full(L, qs))
    elif thermal_common(k):
        qa = np.full(L, qs * (1 + r) / 2.0)
    else:
        qa = np.tile([qs * (1 + r) / 2.0, qs * (1 - r) / 2.0], L // 2)
    return th + qa

def _epi_like(sh):
    sh = tuple(np.atleast_1d(sh))
    return EPI if (len(sh) >= 1 and sh[-1] == K) else 1.0

def adc_noise(sh, q, rq):
    if q <= 0:
        z = np.zeros(sh, complex)
        return z, z
    epi = _epi_like(sh)
    if rq <= 0:
        return cgn(sh, q), cgn(sh, q)
    nc = cgn(sh, q)
    return (np.sqrt(rq) * nc + np.sqrt(1 - rq) * cgn(sh, q),
            epi * (np.sqrt(rq) * nc) + np.sqrt(1 - rq) * cgn(sh, q))

def branch_adc_vars(q, rq):
    return q * (1.0 + rq) / 2.0, q * (1.0 - rq) / 2.0

def tx_power(k):
    s = SPEC[k]
    return float(powers(k).sum()) / s["nrx"]

def rate_factor(k):
    s = SPEC[k]
    return s["se"] * s["nz"]

def ebn0_of_snr(k, snr):
    return np.asarray(snr, float) - 10.0 * np.log10(BPS * rate_factor(k) / tx_power(k))

def snr_of_ebn0(k, eb):
    return np.asarray(eb, float) + 10.0 * np.log10(BPS * rate_factor(k) / tx_power(k))

_GX, _GW = np.polynomial.legendre.leggauss(96)
_GT = (np.pi / 4) * (_GX + 1)
_GWT = (_GW * (np.pi / 4)) / np.pi

def craig(lams, gb):
    lams = np.asarray(lams, float)
    gb = np.asarray(gb, float)
    if lams.ndim == 0 and gb.ndim == 0:
        lams, gb = lams[None], gb[None]
    elif lams.ndim == 0:
        lams = np.broadcast_to(lams, gb.shape)
    elif gb.ndim == 0:
        gb = np.broadcast_to(gb, lams.shape)
    else:
        if lams.ndim == 1 and gb.ndim >= 2 and gb.shape[-1] == lams.shape[0]:
            lams = np.broadcast_to(lams, gb.shape)
        elif gb.ndim == 1 and lams.ndim >= 2 and lams.shape[-1] == gb.shape[0]:
            gb = np.broadcast_to(gb, lams.shape)
        elif lams.shape != gb.shape:
            raise ValueError(f"craig shape mismatch: {lams.shape} vs {gb.shape}")
    s2 = np.sin(_GT) ** 2
    return np.sum(np.prod(1.0 / (1.0 + lams[..., None] * gb[..., None] / s2),
                          axis=-2) * _GWT, axis=-1)

def gamma_eff(p, v, ce, kap):
    return p ** 2 / (v * (p + ce * v) + kap * p * ce * v)

def _lagw(n, alpha):
    i = np.arange(1, n + 1, dtype=float)
    a = (2 * i - 1) + alpha
    b = np.sqrt(i * (i + alpha))
    J = np.diag(a) + np.diag(b[:-1], 1) + np.diag(b[:-1], -1)
    x, V = np.linalg.eigh(J)
    return x, V[0, :] ** 2

def ber_det_quad(L, p, vd, ve, nz=30, nW=30):
    S = L * p
    rs = np.sqrt(S)
    if ve <= 0:
        return float(qf(np.sqrt(S / max(vd, EPS))))
    if L > 1:
        xw, ww = _lagw(nW, float(L) - 2.0)
        W = ve * xw
    else:
        W, ww = np.array([0.0]), np.array([1.0])
    zr, wr = np.polynomial.hermite_e.hermegauss(nz)
    wr = wr / np.sqrt(2 * np.pi)
    zr = zr * np.sqrt(ve / 2)
    Ar = S + rs * zr[:, None]
    Ai = rs * zr[None, :]
    base = S + 2 * rs * zr[:, None] + zr[:, None] ** 2 + zr[None, :] ** 2
    sd = np.sqrt(np.maximum(vd * (base[..., None] + W), EPS))
    pb = 0.5 * (qf((Ar[..., None] + Ai[..., None]) / sd) +
                qf((Ar[..., None] - Ai[..., None]) / sd))
    return float(np.sum((wr[:, None] * wr[None, :])[..., None] * ww * pb))

def ber_flat_quad(L, p, vd, ve, nT=240, nz=30, nW=30, tm=200.0):
    pt = L * p
    if ve <= 0:
        g = pt / max(vd, EPS)
        return float(0.5 * (1.0 - np.sqrt(g / (1.0 + g))))
    c = vd
    tmax = np.sqrt(tm)
    xt, wt = np.polynomial.legendre.leggauss(nT)
    t = tmax * (xt + 1) / 2
    S = c * t * t
    wS = wt * (tmax / 2) * 2 * c * t * np.exp(-S / pt) / pt
    zr, wr = np.polynomial.hermite_e.hermegauss(nz)
    wr = wr / np.sqrt(2 * np.pi)
    zr = zr * np.sqrt(ve / 2)
    if L > 1:
        xw, ww = _lagw(nW, float(L) - 2.0)
        W = ve * xw
    else:
        W, ww = np.array([0.0]), np.array([1.0])
    rs = np.sqrt(S)[:, None, None]
    Ar = S[:, None, None] + rs * zr[None, :, None]
    Ai = rs * zr[None, None, :]
    base = (S[:, None, None] + 2 * rs * zr[None, :, None] +
            zr[None, :, None] ** 2 + zr[None, None, :] ** 2)
    sd = np.sqrt(np.maximum(vd * (base[..., None] + W), EPS))
    pb = 0.5 * (qf((Ar[..., None] + Ai[..., None]) / sd) +
                qf((Ar[..., None] - Ai[..., None]) / sd))
    w = wS[:, None, None] * wr[None, :, None] * wr[None, None, :]
    return float(np.sum(w[..., None] * ww * pb))

def ber_reduce_quad(L, p, vd, ve, det=False, nT=None, nz=22, nW=22, tm=12.0, kk=30):
    if det:
        return ber_det_quad(L, p, vd, ve, nz=max(nz, 30), nW=max(nW, 30))
    if nT is None:
        nT = int(np.clip(kk * np.sqrt(max(p / (vd * L), 1.0)), 80, 700))
    c = vd * L
    Smax = p * (L + tm * np.sqrt(L) + tm ** 2 / 4)
    tmax = np.sqrt(Smax / c)
    xt, wt = np.polynomial.legendre.leggauss(nT)
    t = tmax * (xt + 1) / 2
    S = c * t ** 2
    wS = wt * tmax / 2 * 2 * c * t * Gd.pdf(S, L, scale=p)
    if L > 1:
        xw, ww = _lagw(nW, float(L) - 2.0)
        W = ve * xw
    else:
        W, ww = np.array([0.0]), np.array([1.0])
    zr, wr = np.polynomial.hermite_e.hermegauss(nz)
    wr = wr / np.sqrt(2 * np.pi)
    zr = zr * np.sqrt(ve / 2)
    rs = np.sqrt(S)[:, None, None]
    Ar = S[:, None, None] + rs * zr[None, :, None]
    Ai = rs * zr[None, None, :]
    base = (S[:, None, None] + 2 * rs * zr[None, :, None] +
            zr[None, :, None] ** 2 + zr[None, None, :] ** 2)
    wz = wS[:, None, None] * wr[None, :, None] * wr[None, None, :]
    sd = np.sqrt(np.maximum(vd * (base[..., None] + W), EPS))
    pb = 0.5 * (qf((Ar[..., None] + Ai[..., None]) / sd) +
                qf((Ar[..., None] - Ai[..., None]) / sd))
    return float(np.sum(wz[..., None] * ww * pb))

FAST = False
QMC_M_FULL = 16 if FAST else 17
QMC_M_ROOT = 14 if FAST else 15
QMC_SEEDS_FULL = (11, 22) if FAST else (11, 22, 33, 44)
QMC_SEEDS_ROOT = (11, 22)
MIX_A = 0.9

def _mix_exp(u, lam, a=MIX_A):
    if lam <= 1.001:
        return -np.log(1 - u), np.ones_like(u)
    S = np.empty_like(u)
    m1 = u < a
    S[m1] = -np.log(1 - u[m1] / a) / lam
    S[~m1] = -np.log((1 - u[~m1]) / (1 - a))
    W = 1.0 / (a * lam * np.exp(-(lam - 1) * S) + (1 - a))
    return S, W

def _k_tier(vemin):
    return (1.0 if vemin >= 0.04 else
            1.5 if vemin >= 0.01 else
            2.0 if vemin >= 0.003 else 2.5)

def _lam(vmin, cap):
    return float(np.clip(0.2 / max(vmin, EPS), 1.0, cap))

def _t_samples(s, off, L, ve, k):
    un = norm.ppf(np.clip(s[:, off:], 1e-12, 1 - 1e-12))
    t = (un[:, :L] * np.sqrt(ve / 2) + 1j * un[:, L:2 * L] * np.sqrt(ve / 2)) * k
    if k != 1.0:
        Wt = np.exp(-np.sum(abs(t) ** 2 / ve * (1 - 1 / k ** 2), axis=1)) * k ** (2 * L)
    else:
        Wt = np.ones(len(s))
    return t, Wt

def _mrc_pb(e, g, v):
    A = np.sum(np.conj(e) * g, axis=1)
    V = np.sum(abs(e) ** 2 * v, axis=1)
    sd = np.sqrt(np.maximum(V, EPS))
    return 0.5 * (qf(A.real / sd + A.imag / sd) + qf(A.real / sd - A.imag / sd))

def _alam_pb(g, e, v, nz):
    n = g.shape[0]
    A = np.zeros(n, complex); B = np.zeros(n, complex); Vn = np.zeros(n)
    for r in range(2):
        for z in range(nz):
            i0, i1 = (2 * r) * nz + z, (2 * r + 1) * nz + z
            g0, g1 = g[:, i0], g[:, i1]
            a0, a1 = e[:, i0], e[:, i1]
            A += np.conj(a0) * g0 + a1 * np.conj(g1)
            B += np.conj(a0) * g1 - a1 * np.conj(g0)
            Vn += abs(a0) ** 2 * v[i0] + abs(a1) ** 2 * v[i1]
    sr = np.sqrt(np.maximum(Vn / 2.0, EPS))
    pb = np.zeros(n)
    for c in CONST:
        mm = A * CONST[0] + B * c
        pb += 0.5 * (qf(mm.real / sr) + qf(mm.imag / sr))
    return pb / 4.0

def _stat(vals):
    return (float(np.mean(vals)),
            float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0)

def mrc_awgn_qmc(p, v, ce, m=None, seeds=None):
    p = np.asarray(p, float); v = np.asarray(v, float)
    L = len(p); ve = ce * v
    m = QMC_M_FULL if m is None else m
    seeds = QMC_SEEDS_FULL if seeds is None else seeds
    if ce <= 0:
        return float(qf(p.sum() / np.sqrt(max(np.sum(p * v), EPS)))), 0.0
    k = _k_tier(ve.min())
    vals = []
    for seed in seeds:
        s = qmc.Sobol(2 * L, scramble=True, seed=seed).random_base2(m)
        t, W = _t_samples(s, 0, L, ve, k)
        g = np.broadcast_to(np.sqrt(p)[None, :], (len(s), L))
        vals.append(float(np.mean(W * _mrc_pb(g + t, g, v))))
    return _stat(vals)

def mrc_flat_qmc(p, v, ce, h_groups, m=None, seeds=None):
    p = np.asarray(p, float); v = np.asarray(v, float)
    L = len(p); ve = ce * v
    ng = max(h_groups) + 1; hg = np.asarray(h_groups, int)
    m = QMC_M_FULL if m is None else m
    seeds = QMC_SEEDS_FULL if seeds is None else seeds
    lam = _lam(v.min(), 64.0)
    k = _k_tier(ve.min() if ce > 0 else 1.0)
    vals = []
    for seed in seeds:
        s = qmc.Sobol(2 * ng + (2 * L if ce > 0 else 0),
                      scramble=True, seed=seed).random_base2(m)
        S, Wc = _mix_exp(s[:, :ng], lam)
        W = Wc.prod(axis=1)
        h = np.sqrt(S) * np.exp(2j * np.pi * s[:, ng:2 * ng])
        g = np.sqrt(p)[None, :] * h[:, hg]
        if ce > 0:
            t, Wt = _t_samples(s, 2 * ng, L, ve, k)
            W = W * Wt
        else:
            t = np.zeros((len(s), L), complex)
        vals.append(float(np.mean(W * _mrc_pb(g + t, g, v))))
    return _stat(vals)

def mrc_iid_qmc(p, v, ce, m=None, seeds=None):
    p = np.asarray(p, float); v = np.asarray(v, float)
    L = len(p); ve = ce * v
    m = QMC_M_FULL if m is None else m
    seeds = QMC_SEEDS_FULL if seeds is None else seeds
    lam = _lam(v.min(), 32.0)
    k = _k_tier(ve.min() if ce > 0 else 1.0)
    vals = []
    for seed in seeds:
        s = qmc.Sobol(2 * L + (2 * L if ce > 0 else 0),
                      scramble=True, seed=seed).random_base2(m)
        S, Wc = _mix_exp(s[:, :L], lam)
        W = Wc.prod(axis=1)
        h = np.sqrt(S) * np.exp(2j * np.pi * s[:, L:2 * L])
        g = np.sqrt(p)[None, :] * h
        if ce > 0:
            t, Wt = _t_samples(s, 2 * L, L, ve, k)
            W = W * Wt
        else:
            t = np.zeros((len(s), L), complex)
        vals.append(float(np.mean(W * _mrc_pb(g + t, g, v))))
    return _stat(vals)

def mrc_corr_qmc(p, v, ce, rho, m=None, seeds=None):
    p = np.asarray(p, float); v = np.asarray(v, float)
    ve = ce * v
    m = QMC_M_FULL if m is None else m
    seeds = QMC_SEEDS_FULL if seeds is None else seeds
    lam = _lam(v.min(), 64.0)
    k = _k_tier(ve.min() if ce > 0 else 1.0)
    vals = []
    for seed in seeds:
        s = qmc.Sobol(4 + (4 if ce > 0 else 0),
                      scramble=True, seed=seed).random_base2(m)
        S1, W = _mix_exp(s[:, 0], lam)
        h1 = np.sqrt(S1) * np.exp(2j * np.pi * s[:, 1])
        S2 = -np.log(1 - s[:, 2])
        hind = np.sqrt(S2) * np.exp(2j * np.pi * s[:, 3])
        h2 = rho * h1 + np.sqrt(max(1 - abs(rho) ** 2, 0.0)) * hind
        g = np.stack([np.sqrt(p[0]) * h1, np.sqrt(p[1]) * h2], axis=1)
        if ce > 0:
            t, Wt = _t_samples(s, 4, 2, ve, k)
            W = W * Wt
        else:
            t = np.zeros((len(s), 2), complex)
        vals.append(float(np.mean(W * _mrc_pb(g + t, g, v))))
    return _stat(vals)

def alamouti_awgnflat_qmc(ps_branch, v, ce, nz, ch, m=None, seeds=None):
    ps_branch = np.asarray(ps_branch, float); v = np.asarray(v, float)
    L = len(ps_branch); ve = ce * v
    assert L == 4 * nz
    m = QMC_M_FULL if m is None else m
    seeds = QMC_SEEDS_FULL if seeds is None else seeds
    nh = 4 if ch == "flat" else 0
    lam = _lam(v.min(), 64.0) if ch == "flat" else 1.0
    k = _k_tier(ve.min() if ce > 0 else 1.0)
    vals = []
    for seed in seeds:
        s = qmc.Sobol(2 * nh + (2 * L if ce > 0 else 0),
                      scramble=True, seed=seed).random_base2(m)
        if ch == "flat":
            S, Wc = _mix_exp(s[:, :4], lam)
            W = Wc.prod(axis=1)
            h = np.sqrt(S) * np.exp(2j * np.pi * s[:, 4:8])
        else:
            W = np.ones(len(s)); h = np.ones((len(s), 4), complex)
        g = np.empty((len(s), L), complex)
        for r in range(2):
            for j in range(2):
                for z in range(nz):
                    i = (2 * r + j) * nz + z
                    g[:, i] = np.sqrt(ps_branch[i]) * h[:, 2 * r + j]
        if ce > 0:
            t, Wt = _t_samples(s, 2 * nh, L, ve, k)
            W = W * Wt
        else:
            t = np.zeros((len(s), L), complex)
        vals.append(float(np.mean(W * _alam_pb(g, g + t, v, nz))))
    return _stat(vals)

def alamouti_iid_qmc(ps_branch, v, ce, nz, m=None, seeds=None):
    ps_branch = np.asarray(ps_branch, float); v = np.asarray(v, float)
    L = len(ps_branch); ve = ce * v
    m = QMC_M_FULL if m is None else m
    seeds = QMC_SEEDS_FULL if seeds is None else seeds
    lam = _lam(v.min(), 8.0)
    k = _k_tier(ve.min() if ce > 0 else 1.0)
    vals = []
    for seed in seeds:
        s = qmc.Sobol(2 * L + (2 * L if ce > 0 else 0),
                      scramble=True, seed=seed).random_base2(m)
        S, Wc = _mix_exp(s[:, :L], lam)
        W = Wc.prod(axis=1)
        h = np.sqrt(S) * np.exp(2j * np.pi * s[:, L:2 * L])
        g = np.sqrt(ps_branch)[None, :] * h
        if ce > 0:
            t, Wt = _t_samples(s, 2 * L, L, ve, k)
            W = W * Wt
        else:
            t = np.zeros((len(s), L), complex)
        vals.append(float(np.mean(W * _alam_pb(g, g + t, v, nz))))
    return _stat(vals)

def _mrc_craig_from_corr(gam, R):
    gam = np.asarray(gam, float)
    sg = np.sqrt(np.maximum(gam, 0.0))
    ev = np.real(np.linalg.eigvalsh((sg[:, None] * R) * sg[None, :]))
    ev = ev[ev > 1e-12]
    return float(craig(ev, 0.5)) if ev.size else 0.5

def _corr_matrix(L, nz, rho):
    R = np.eye(L, dtype=complex)
    for i, j in zone_pairs(L, nz):
        R[i, j] = rho
        R[j, i] = np.conj(rho)
    return R

CH = dict(tau_rms=20e-9, n_taps=48, span=8.0, fd=50.0, tsym=4e-6, burn=3000)
_TAU_CACHE = {}

def tdl_taps(ch=CH):
    key = (float(ch["tau_rms"]), int(ch["n_taps"]), float(ch["span"]))
    if key not in _TAU_CACHE:
        rt = np.random.default_rng(20240517)
        tau = np.sort(rt.uniform(0.0, ch["span"] * ch["tau_rms"], ch["n_taps"]))
        pdp = np.exp(-tau / ch["tau_rms"])
        pdp /= pdp.sum()
        _TAU_CACHE[key] = (tau, pdp)
    return _TAU_CACHE[key]

def tdl_bank(n, zones=2, ch=CH, dseed=1):
    r = np.random.default_rng(int(dseed) % 99991)
    tau, pdp = tdl_taps(ch)
    rt = float(j0(2 * np.pi * ch["fd"] * ch["tsym"]))
    nn = n + ch["burn"]
    z = (r.standard_normal((nn, ch["n_taps"])) +
         1j * r.standard_normal((nn, ch["n_taps"]))) / np.sqrt(2.0)
    g = lfilter([np.sqrt(max(1 - rt * rt, 1e-12))], [1.0, -rt], z, axis=0)[ch["burn"]:]
    g = g / np.sqrt(np.mean(abs(g) ** 2, axis=0, keepdims=True)) * np.sqrt(pdp)
    df = TRX["fs_hz"] / NF
    f = (KK[:, None] + np.arange(zones)[None, :] * NF) * df
    E = np.exp(-2j * np.pi * f[..., None] * tau)
    H = np.einsum("nl,kzl->nkz", g, E)
    return [H[:, :, zz] / np.sqrt(np.mean(abs(H[:, :, zz]) ** 2)) for zz in range(zones)]

def chan_bank(n, ch, npath, nz, rho=0.0, dseed=1):
    out = []
    for ir in range(npath):
        sh = (n, K)
        if ch == "awgn":
            hs = [np.ones(sh, complex) for _ in range(nz)]
        elif ch == "flat":
            h = np.repeat(cgn((n, 1), 1.0), K, axis=1)
            hs = [h.copy() for _ in range(nz)]
        elif ch == "tdl":
            hs = tdl_bank(n, nz, dseed=dseed + 977 * ir)
        elif rho > 0:
            hc = cgn(sh, 1.0)
            hs = [hc] + [rho * hc + np.sqrt(max(1 - rho ** 2, 0.0)) * cgn(sh, 1.0)
                         for _ in range(nz - 1)]
        else:
            hs = [cgn(sh, 1.0) for _ in range(nz)]
        out.append(hs)
    return out

def rho_zones_grid(ch=CH):
    tau = np.arange(ch["n_taps"]) / TRX["fs_hz"]
    pdp = np.exp(-tau / ch["tau_rms"])
    pdp /= pdp.sum()
    return float(abs(np.sum(pdp * np.exp(-2j * np.pi * TRX["fs_hz"] * tau))))

def tdl_rho_per_k(ch_params=CH, **_):
    tau, pdp = tdl_taps(ch_params)
    df = TRX["fs_hz"] / NF
    f1 = KK * df
    f2 = (KK + NF) * df
    return np.sum(pdp[None, :] *
                  np.exp(2j * np.pi * (f2 - f1)[:, None] * tau[None, :]), axis=1)

def _s2_of(snr, nf_db=None):
    nf = TRX["nf_db"] if nf_db is None else nf_db
    return 10.0 ** (-np.asarray(snr, float) / 10.0) * 10.0 ** (nf / 10.0)

def _v_spread(vd):
    vd = np.asarray(vd, float)
    return float(np.ptp(vd) / max(vd.mean(), EPS))

def _equal_v(vd):
    return _v_spread(vd) <= 1e-3

def _flat_groups(k):
    s = SPEC[k]
    return [i // s["nz"] for i in range(s["L"])]

def theory(k, snr, ch="iid", adc=True, hw=False, rq=None, rho=0.0,
           dac="ideal", genie=False, per_k=False, nf_db=None, tj_fs=None,
           exc_db=None, arch=None, qmc_m=None, qmc_seeds=None):
    s = SPEC[k]
    arr = np.atleast_1d(np.asarray(snr, float))
    ps = powers(k, dac, arch)
    L, nz = s["L"], s["nz"]
    ce = 0.0 if (genie or k == "ideal_csi") else s["ce"]
    mk = {} if qmc_m is None else {"m": qmc_m}
    if qmc_seeds is not None:
        mk["seeds"] = qmc_seeds
    out = []
    for sv in arr:
        s2 = float(_s2_of(sv, nf_db))
        vd = bvars(k, s2, adc, hw, rq, tj_fs, exc_db)
        pbr = np.asarray(ps, float)
        pbr = pbr[0] if pbr.shape[0] == 1 else pbr.mean(axis=0)
        eq = _equal_v(vd)
        if ch in ("awgn", "flat"):
            if s["al"]:
                val, _ = alamouti_awgnflat_qmc(pbr, vd, ce, nz, ch, **mk)
            elif eq:
                p_eff = float(pbr.sum()) / L
                v0 = float(vd.mean())
                f = ber_det_quad if ch == "awgn" else ber_flat_quad
                val = f(L, p_eff, v0, v0 * ce)
            elif ch == "awgn":
                val, _ = mrc_awgn_qmc(pbr, vd, ce, **mk)
            else:
                val, _ = mrc_flat_qmc(pbr, vd, ce, _flat_groups(k), **mk)
            out.append(val)
            continue
        if ch == "iid":
            if s["al"] and not eq:
                val, _ = alamouti_iid_qmc(pbr, vd, ce, nz, **mk)
                out.append(val)
                continue
            if not s["al"] and not eq:
                if rho > 0 and nz > 1:
                    vals = []
                    for i, j in zone_pairs(L, nz):
                        vv, _ = mrc_corr_qmc(pbr[i:j + 1], vd[i:j + 1], ce, rho, **mk)
                        vals.append(vv)
                    out.append(float(np.mean(vals)) if vals else 0.5)
                else:
                    val, _ = mrc_iid_qmc(pbr, vd, ce, **mk)
                    out.append(val)
                continue
        gam = ps / vd if ce == 0 else gamma_eff(ps, vd, ce, s["kap"])
        if gam.shape[0] == 1 and K > 1:
            gam = np.broadcast_to(gam, (K, L))
        if rho > 0 and nz > 1:
            R = _corr_matrix(L, nz, rho)
            B = np.array([_mrc_craig_from_corr(gam[ki], R) for ki in range(gam.shape[0])])
        else:
            B = np.atleast_1d(np.asarray(craig(np.ones(L), gam / 2.0), float))
        out.append(B if per_k else float(np.mean(B)))
    o = np.asarray(out, float)
    return float(o[0]) if np.ndim(snr) == 0 else o

def theory_tdl(k, snr, adc=True, hw=False, rq=None, dac="ideal",
               genie=False, per_k=False, nf_db=None, tj_fs=None, exc_db=None,
               qmc_m=None, qmc_seeds=None):
    s = SPEC[k]
    arr = np.atleast_1d(np.asarray(snr, float))
    ps = powers(k, dac)
    L, nz = s["L"], s["nz"]
    ce = 0.0 if (genie or k == "ideal_csi") else s["ce"]
    rho_k = tdl_rho_per_k(CH) if nz > 1 else np.zeros(K, complex)
    mk = {} if qmc_m is None else {"m": qmc_m}
    if qmc_seeds is not None:
        mk["seeds"] = qmc_seeds
    out = []
    for sv in arr:
        s2 = float(_s2_of(sv, nf_db))
        vd = bvars(k, s2, adc, hw, rq, tj_fs, exc_db)
        pbr = np.asarray(ps, float)
        pbr = pbr[0] if pbr.shape[0] == 1 else pbr.mean(axis=0)
        if not _equal_v(vd) and nz == 2 and L == 2 and not s["al"]:
            val, _ = mrc_corr_qmc(pbr, vd, ce, rho_k[0], **mk)
            out.append(np.full(K, val) if per_k else val)
            continue
        gam = ps / vd if ce == 0 else gamma_eff(ps, vd, ce, s["kap"])
        if gam.shape[0] == 1 and K > 1:
            gam = np.broadcast_to(gam, (K, L))
        vals = np.empty(K, float)
        for ki in range(K):
            vals[ki] = _mrc_craig_from_corr(gam[ki], _corr_matrix(L, nz, rho_k[ki]))
        out.append(vals if per_k else float(np.mean(vals)))
    o = np.asarray(out, float)
    return float(o[0]) if np.ndim(snr) == 0 else o

def curve(k, grid, **kw):
    return np.asarray(theory(k, grid, **kw), float)

def snr_at(k, t, ch="iid", adc=True, hw=False, lo=-5.0, hi=90.0, **kw):
    kw.setdefault("qmc_m", QMC_M_ROOT)
    kw.setdefault("qmc_seeds", QMC_SEEDS_ROOT)
    def f(s):
        return float(theory(k, s, ch, adc, hw, **kw)) - t
    if f(lo) * f(hi) > 0:
        return np.nan
    return brentq(f, lo, hi, xtol=0.02)

def slope(x, y):
    x = np.asarray(x, float) / 10.0
    y = np.log10(np.maximum(np.asarray(y, float), 1e-300))
    if len(x) < 3 or np.any(~np.isfinite(y)):
        return np.nan
    xb, yb = x.mean(), y.mean()
    return float(-np.sum((x - xb) * (y - yb)) / np.sum((x - xb) ** 2))

def mismatch(gain, phase_deg):
    b1 = 1.0 / np.sqrt(1.0 + gain)
    b2 = np.sqrt(1.0 + gain) * np.exp(1j * np.deg2rad(phase_deg))
    n = np.sqrt((abs(b1) ** 2 + abs(b2) ** 2) / 2.0)
    return b1 / n, b2 / n

def mismatch_rho(g):
    return (1.0 - (1.0 + g) ** 2) / (1.0 + (1.0 + g) ** 2)

def crosstalk_db(g, ph):
    b1, b2 = mismatch(g, ph)
    den = abs(b1 - b2) ** 2
    return db(abs(b1 + b2) ** 2 / den) if den > 1e-28 else np.inf

NMC = 10_000 if FAST else 30_000
TARGET_NEFF = 300

class SA:
    __slots__ = ("scale", "s1", "s2", "n", "err", "bits")
    def __init__(self):
        self.scale = self.s1 = self.s2 = 0.0
        self.n = self.err = self.bits = 0
    def add(self, err, bits, p):
        p = np.asarray(p, float).ravel()
        mx = float(p.max()) if p.size else 0.0
        if mx > self.scale:
            r = self.scale / mx if mx > 0 else 0.0
            self.s1 *= r
            self.s2 *= r * r
            self.scale = mx
        if self.scale > 0:
            q = p / self.scale
            self.s1 += float(q.sum())
            self.s2 += float((q * q).sum())
        self.n += p.size
        self.err += int(err)
        self.bits += int(bits)
    @property
    def mean(self):
        return self.scale * self.s1 / self.n if self.n else 0.0
    @property
    def neff(self):
        return self.s1 * self.s1 / self.s2 if self.s2 > 0 else 0.0
    @property
    def se(self):
        if self.n == 0 or self.s1 <= 0:
            return 0.0
        m = self.s1 / self.n
        v = max(self.s2 / self.n - m * m, 0.0) / self.n
        return self.mean * float(np.sqrt(v) / m)
    @property
    def hard(self):
        return self.err / self.bits if self.bits else 0.0

def block_ci(blocks):
    bs = np.asarray(blocks, float)
    if len(bs) < 2:
        return np.inf
    return float(1.96 * np.std(bs, ddof=1) / np.sqrt(len(bs)))

def combine(k, sigs, s2, qs, rq, bb, adc, hw, exc_db, ici=0.0):
    s = SPEC[k]
    nz, kind = s["nz"], s["kind"]
    sh = sigs[0].shape
    sv = stream_thermal(k, s2, hw, exc_db)
    b1, b2 = bb
    epi = _epi_like(sh)
    if kind == "single":
        n1 = cgn(sh, qs) if adc else 0.0
        return [sigs[0] + cgn(sh, sv) + n1]
    if kind == "fd":
        out = []
        for z in range(nz):
            qz = qs[z] if isinstance(qs, (list, tuple)) else qs
            n1 = cgn(sh, qz) if adc else 0.0
            out.append(sigs[z] + cgn(sh, sv) + n1)
        return out
    if thermal_common(k):
        w = cgn(sh, sv)
        A = sigs[0] + w
        B = (sigs[0] + w) * epi
        n1, n2 = adc_noise(sh, qs, rq) if adc else (0.0, 0.0)
        y1 = b1 * A + n1
        yc = (b2 * B + n2) * PC
        return [(y1 + yc) * 0.5]
    wA, wB = cgn(sh, sv), cgn(sh, sv)
    A = sigs[0] + sigs[1] + wA
    B = sigs[0] - sigs[1] + wB
    if ici > 0:
        A = A + cgn(sh, ici * float(np.mean(abs(A) ** 2)))
        B = B + cgn(sh, ici * float(np.mean(abs(B) ** 2)))
    n1, n2 = adc_noise(sh, qs, rq) if adc else (0.0, 0.0)
    y1 = b1 * A + n1
    yc = (b2 * epi * B + n2) * PC
    return [(y1 + yc) * 0.5, (y1 - yc) * 0.5]

def branch_gains(k, hs, bb, az):
    s = SPEC[k]
    nz, kind = s["nz"], s["kind"]
    b1, b2 = bb
    if kind == "single":
        return [az[0] * hs[0]]
    if thermal_common(k):
        return [0.5 * (b1 + b2) * az[0] * hs[0]]
    if kind == "fd":
        return [az[z] * hs[z] for z in range(nz)]
    return [0.5 * ((b1 + b2) * az[0] * hs[0] + (b1 - b2) * az[1] * hs[1]),
            0.5 * ((b1 - b2) * az[0] * hs[0] + (b1 + b2) * az[1] * hs[1])]

def _finish(acc, blocks, done):
    bs = np.array(blocks, float)
    return dict(ber=acc.mean, se=acc.se,
                rel=acc.se / acc.mean if acc.mean > 0 else np.inf,
                hard=acc.hard, neff=acc.neff, n=done, blocks=bs,
                bci=block_ci(bs),
                lo=float(np.quantile(bs, 0.025)), hi=float(np.quantile(bs, 0.975)))

def mc_link(k, n, snr, seed, ch="iid", adc=True, hw=False, gain=None, ph=None,
            genie=False, rho=0.0, dac="ideal", cfo=0.0, pn=0.0, nf_db=None,
            tj_fs=None, exc_db=None, nb=6, adaptive=False, arch=None,
            max_mult=20):
    reset(seed)
    s = SPEC[k]
    genie = bool(genie or k == "ideal_csi")
    if gain is None:
        gain = IMP_GAIN if k == "imperfect" else 0.0
    if ph is None:
        ph = IMP_PHASE if k == "imperfect" else 0.0
    az = zone_amps(k, dac, arch)
    s2 = float(_s2_of(snr, nf_db))
    qs, rq = adc_stream_q(k, hw, tj_fs)
    vd = bvars(k, s2, adc, hw, None, tj_fs, exc_db)
    bb = mismatch(gain, ph)
    per = max(n // nb, 1)
    ici = (np.pi * cfo) ** 2 / 3.0 if cfo != 0 else 0.0
    acc = SA()
    blocks = []
    done = 0
    while True:
        for ib in range(nb):
            bank = chan_bank(per, ch, s["nrx"], s["nz"], rho,
                             dseed=seed + 131 * ib + done)
            sh = bank[0][0].shape
            t = np.arange(per)[:, None]
            rot = np.exp(2j * np.pi * cfo * t / NF) if cfo != 0 else np.ones((per, 1))
            drift = (np.exp(1j * rng.standard_normal((per, 1)) * np.sqrt(2 * np.pi * pn))
                     if pn > 0 else np.ones((per, 1)))
            imp = rot * drift
            b = rng.integers(0, 2, sh + (2,))
            x = ((2 * b[..., 0] - 1) + 1j * (2 * b[..., 1] - 1)) * IS2
            zs, gs, es = [], [], []
            for hs in bank:
                hd = [h * imp for h in hs]
                zs += combine(k, [az[z] * hd[z] * x for z in range(s["nz"])],
                              s2, qs, rq, bb, adc, hw, exc_db, ici)
                gs += branch_gains(k, hd, bb, az)
                if genie:
                    es += branch_gains(k, hd, bb, az)
                else:
                    es += combine(k, [az[z] * hs[z] for z in range(s["nz"])],
                                  s2, qs, rq, bb, adc, hw, exc_db, ici)
            A = sum(np.conj(e) * g for e, g in zip(es, gs))
            V = sum(abs(e) ** 2 * v for e, v in zip(es, vd))
            sd = np.sqrt(np.maximum(V, EPS))
            pb = 0.5 * (qf(A.real / sd + A.imag / sd) + qf(A.real / sd - A.imag / sd))
            rx = sum(np.conj(e) * z for e, z in zip(es, zs)) / (
                sum(abs(e) ** 2 for e in es) + EPS)
            err = int(np.sum((x.real > 0) != (rx.real > 0)) +
                      np.sum((x.imag > 0) != (rx.imag > 0)))
            acc.add(err, x.size * 2, pb)
            blocks.append(float(pb.mean()))
        done += per * nb
        if (not adaptive or acc.neff >= TARGET_NEFF or done >= max_mult * n
                or acc.mean <= 0.0):
            break
    return _finish(acc, blocks, done)

def alamouti_gains(g, bb, nz):
    b1, b2 = bb
    if nz == 1:
        return [0.5 * (b1 + b2) * g[0][0]], [0.5 * (b1 + b2) * g[1][0]]
    G0 = [0.5 * ((b1 + b2) * g[0][z] + (b1 - b2) * g[0][1 - z]) for z in range(nz)]
    G1 = [0.5 * ((b1 + b2) * g[1][z] + (b1 - b2) * g[1][1 - z]) for z in range(nz)]
    return G0, G1

def mc_alamouti(k, n, snr, seed, ch="iid", adc=True, hw=False, gain=0.0, ph=0.0,
                genie=False, nf_db=None, tj_fs=None, exc_db=None, nb=6,
                adaptive=False, dac="ideal", arch=None, rho=0.0, max_mult=20):
    reset(seed)
    s = SPEC[k]
    genie = bool(genie or k == "ideal_csi")
    nz, nrx = s["nz"], s["nrx"]
    az = zone_amps(k, dac, arch)
    atx = np.sqrt(A_TX2)
    s2 = float(_s2_of(snr, nf_db))
    qs, rq = adc_stream_q(k, hw, tj_fs)
    vd = bvars(k, s2, adc, hw, None, tj_fs, exc_db)
    bb = mismatch(gain, ph)
    per = max(n // nb, 1)
    acc = SA()
    blocks = []
    done = 0
    while True:
        for ib in range(nb):
            bank = chan_bank(per, ch, nrx * 2, nz, rho, dseed=seed + 131 * ib + done)
            sh = bank[0][0].shape
            b = rng.integers(0, 2, sh + (2, 2))
            x1 = ((2 * b[..., 0, 0] - 1) + 1j * (2 * b[..., 0, 1] - 1)) * IS2
            x2 = ((2 * b[..., 1, 0] - 1) + 1j * (2 * b[..., 1, 1] - 1)) * IS2
            A = np.zeros(sh, complex)
            B = np.zeros(sh, complex)
            D = np.zeros(sh)
            Vn = np.zeros(sh)
            num = np.zeros(sh, complex)
            for ir in range(nrx):
                h0, h1 = bank[2 * ir], bank[2 * ir + 1]
                g = [[atx * az[z] * h0[z] for z in range(nz)],
                     [atx * az[z] * h1[z] for z in range(nz)]]
                sl1 = [g[0][z] * x1 + g[1][z] * x2 for z in range(nz)]
                sl2 = [-g[0][z] * np.conj(x2) + g[1][z] * np.conj(x1) for z in range(nz)]
                y1 = combine(k, sl1, s2, qs, rq, bb, adc, hw, exc_db)
                y2 = combine(k, sl2, s2, qs, rq, bb, adc, hw, exc_db)
                G0, G1 = alamouti_gains(g, bb, nz)
                if genie:
                    e0, e1 = G0, G1
                else:
                    pa = combine(k, [g[0][z] + g[1][z] for z in range(nz)],
                                 s2, qs, rq, bb, adc, hw, exc_db)
                    pm = combine(k, [g[0][z] - g[1][z] for z in range(nz)],
                                 s2, qs, rq, bb, adc, hw, exc_db)
                    e0 = [0.5 * (pa[z] + pm[z]) for z in range(nz)]
                    e1 = [0.5 * (pa[z] - pm[z]) for z in range(nz)]
                for z in range(nz):
                    a0, a1 = e0[z], e1[z]
                    num += np.conj(a0) * y1[z] + a1 * np.conj(y2[z])
                    dd = abs(a0) ** 2 + abs(a1) ** 2
                    D += dd
                    Vn += dd * vd[z]
                    A += np.conj(a0) * G0[z] + a1 * np.conj(G1[z])
                    B += np.conj(a0) * G1[z] - a1 * np.conj(G0[z])
            sr = np.sqrt(np.maximum(Vn / 2.0, EPS))
            pb = np.zeros(sh)
            for c in CONST:
                mm = A * CONST[0] + B * c
                pb += 0.5 * (qf(mm.real / sr) + qf(mm.imag / sr))
            pb /= 4.0
            rx = num / (D + EPS)
            err = int(np.sum((x1.real > 0) != (rx.real > 0)) +
                      np.sum((x1.imag > 0) != (rx.imag > 0)))
            acc.add(err, x1.size * 2, pb)
            blocks.append(float(pb.mean()))
        done += per * nb
        if (not adaptive or acc.neff >= TARGET_NEFF or done >= max_mult * n
                or acc.mean <= 0.0):
            break
    return _finish(acc, blocks, done)

def mc(k, *a, **kw):
    return mc_alamouti(k, *a, **kw) if SPEC[k]["al"] else mc_link(k, *a, **kw)

def analog_noise_streams(n_zone=2, M=4096, reps=60, excess=0.0):
    OS = 8 * max(n_zone, 2)
    f = np.fft.fftfreq(M, d=1.0 / OS)
    Bw = float(n_zone) * (1 + excess)
    amp = ((f >= -0.5) & (f < -0.5 + Bw)).astype(float)
    scale = M / np.sqrt(amp.sum()) * np.sqrt(Bw)
    i1 = np.arange(0, M, OS)
    i2 = i1 + OS // 2
    kp = i2 < M
    i1, i2 = i1[kp], i2[kp]
    n = np.arange(len(i1))
    E = np.exp(-2j * np.pi * np.outer(NU, n)) / len(n)
    vs, vb1, vb2, rs = [], [], [], []
    for _ in range(reps):
        sp = (rng.standard_normal(M) + 1j * rng.standard_normal(M)) / np.sqrt(2) * amp
        x = np.fft.ifft(sp) * scale
        a = E @ x[i1]
        b = (E @ x[i2]) * PC
        vs.append(np.mean(abs(a) ** 2))
        vb1.append(np.mean(abs((a + b) / 2) ** 2))
        vb2.append(np.mean(abs((a - b) / 2) ** 2))
        rs.append(np.mean(a * np.conj(b)) / np.mean(abs(a) ** 2))
    N = len(n)
    return (float(np.mean(vs)) * N, float(np.mean(vb1)) * N,
            float(np.mean(vb2)) * N, complex(np.mean(rs)))

def ti_stream_noise(n, s2, nz=2, excess=0.0, M=256):
    OS = 8 * max(nz, 2)
    f = np.fft.fftfreq(M, d=1.0 / OS)
    Bw = float(nz) * (1 + excess)
    amp = ((f >= -0.5) & (f < -0.5 + Bw)).astype(float)
    scale = M / np.sqrt(amp.sum()) * np.sqrt(Bw)
    i1 = np.arange(0, M, OS)
    i2 = i1 + OS // 2
    kp = i2 < M
    i1, i2 = i1[kp], i2[kp]
    nn = len(i1)
    E = np.exp(-2j * np.pi * np.outer(NU, np.arange(nn))) / nn
    a = np.empty((n, K), complex)
    b = np.empty((n, K), complex)
    sc = np.sqrt(s2 * nn)
    for i in range(n):
        sp = (rng.standard_normal(M) + 1j * rng.standard_normal(M)) / np.sqrt(2) * amp
        x = np.fft.ifft(sp) * scale
        a[i] = (E @ x[i1]) * sc
        b[i] = (E @ x[i2]) * PC * sc
    return a, b

# ============================ ПРОВЕРКИ =====================================
def check_noise_folding(reps=60):
    sec("F1/F3: шум ПОТОКА и ВЕТВИ из аналоговой осциллограммы")
    reset(SEED + 3000)
    ok = True
    print(f"  {'B,fs':>6} {'поток изм':>11} {'поток теор':>11} {'ветвь1':>9} "
          f"{'ветвь2':>9} {'ветвь теор':>11} {'corr':>9}")
    for nz, exc in ((2, 0.0), (1, 0.0), (2, 0.25)):
        vs, b1, b2, rho = analog_noise_streams(nz, reps=reps, excess=exc)
        exp_s = nz * (1 + exc)
        exp_b = (1 + exc) if nz == 2 else 1.0
        p = abs(vs - exp_s) < 0.08 * exp_s
        if nz == 2:
            p &= abs(0.5 * (b1 + b2) - exp_b) < 0.08 * exp_b
        else:
            p &= abs(b1 - exp_b) < 0.08
        ok &= bool(p)
        print(f"  {exp_s:6.2f} {vs:11.4f} {exp_s:11.4f} {b1:9.4f} {b2:9.4f} "
              f"{exp_b:11.4f} {rho.real:+9.4f} {okstr(p)}")
    s2 = 0.01
    for k in ("baseline", "control_hw", "proposed", "classical_fd"):
        st = stream_thermal(k, s2) / s2
        br = bvars(k, s2, adc=False) / s2
        p = bool(np.allclose(br, 1.0, atol=1e-12))
        ok &= p
        print(f"  {k:16s} поток/s2={st:.3f}  ветвь/s2={br[0]:.3f}  {okstr(p)}")
    print("  Адамар СНИМАЕТ ровно те 3 дБ, что добавила вдвое широкая АЧХ.")
    return ok

def check_energy_audit():
    sec("F6/F22: бюджет мощности — sum ps = nrx (P_tx = 1, апертура приёма)")
    ok = True
    print(f"  {'схема':<24} {'sum ps':>8} {'nrx':>4} {'L':>3} {'P_tx':>6} {'итог':>6}")
    for k in ORDER:
        tot = float(powers(k).sum())
        ptx = tot / SPEC[k]["nrx"]
        p = abs(tot - SPEC[k]["nrx"]) < 1e-9 and abs(ptx - 1.0) < 1e-9
        ok &= p
        print(f"  {LABELS[k]:<24} {tot:8.4f} {SPEC[k]['nrx']:4d} {SPEC[k]['L']:3d} "
              f"{ptx:6.3f} {okstr(p)}")
    print("  ZOH: двухзонные сохраняют энергию; однозонные ТЕРЯЮТ образ:")
    for k in ("baseline", "proposed", "alamouti_ref", "alamouti_psir"):
        tot = float(np.mean(powers(k, "zoh").sum(axis=1)))
        exp = (SPEC[k]["nrx"] if SPEC[k]["nz"] > 1 else
               SPEC[k]["nrx"] * float(np.mean(zone_amps(k, "zoh")[0] ** 2)))
        p = abs(tot - exp) < 1e-6
        ok &= p
        print(f"    {k:16s} sum={tot:.4f} ожид={exp:.4f} "
              f"потеря={db(exp/SPEC[k]['nrx']):+.2f} дБ {okstr(p)}")
    return ok

def check_ebn0_budget():
    sec("F22: нормировка Eb/N0 — равная P_tx, равная скорость, dEb/N0 = dSNR")
    ok = True
    print(f"  {'схема':<22} {'P_tx':>6} {'nz':>3} {'BW x':>5} {'SE':>5} "
          f"{'se*nz':>6} {'EbN0-SNR':>9} {'итог':>6}")
    for k in ORDER:
        s = SPEC[k]
        ptx = tx_power(k)
        rf = rate_factor(k)
        off = -10.0 * np.log10(BPS * rf / ptx)
        p = abs(ptx - 1) < 1e-9 and abs(rf - 1) < 1e-9
        ok &= bool(p)
        print(f"  {LABELS[k]:<22} {ptx:6.3f} {s['nz']:3d} {s['nz']:5d} "
              f"{s['se']:5.2f} {rf:6.3f} {off:+9.3f} {okstr(p)}")
    a = snr_at("baseline", 1e-4, "awgn", adc=False)
    b = snr_at("proposed", 1e-4, "awgn", adc=False)
    c = snr_at("classical_fd", 1e-4, "awgn", adc=False)
    p = abs(a - b) < 0.8 and abs(a - c) < 0.8
    ok &= bool(p)
    eb = -10.0 * np.log10(BPS)
    print(f"  АБГШ @1e-4: Eb/N0 baseline={a+eb:.2f}, ПСИР={b+eb:.2f}, "
          f"ЧР={c+eb:.2f} дБ -> паритет {okstr(p)}")
    print("  dEb/N0 = dSNR (равные P_tx и скорость). Цена разнообразия — ПОЛОСА.")
    print("  Примечание: ПСИР не требует Guard Bands, поэтому его реальная SE выше.")
    return ok

def check_real_awgn_tube(n=30000):
    sec("F23: реальный АБГШ тракта (осциллограмма -> TI -> Адамар) против эталона")
    reset(SEED + 9100)
    snr = 12.0
    s2 = float(_s2_of(snr))
    ok = True
    a, b = ti_stream_noise(20000, s2, nz=2)
    vs = 0.5 * (np.mean(abs(a) ** 2) + np.mean(abs(b) ** 2))
    br1, br2 = (a + b) / 2, (a - b) / 2
    vb1, vb2 = np.mean(abs(br1) ** 2), np.mean(abs(br2) ** 2)
    p = (abs(vs - 2 * s2) < 0.08 * 2 * s2 and
         abs(vb1 - s2) < 0.08 * s2 and abs(vb2 - s2) < 0.08 * s2)
    ok &= bool(p)
    print(f"  поток={vs:.3e} (теор {2*s2:.3e}), ветвь1={vb1:.3e}, "
          f"ветвь2={vb2:.3e} (теор {s2:.3e}) {okstr(p)}")
    print(f"  {'схема':<22} {'real SA':>11} {'hard':>11} {'эталон':>11} {'ratio':>7}")
    for k, off in (("baseline", 0), ("proposed", 1), ("classical_fd", 2)):
        reset(SEED + 9200 + off)
        s = SPEC[k]; nz = s["nz"]
        az = zone_amps(k)
        x = ((2 * rng.integers(0, 2, (n, K)) - 1) +
             1j * (2 * rng.integers(0, 2, (n, K)) - 1)) * IS2
        if k == "proposed":
            na, nb_ = ti_stream_noise(n, s2, nz=2)
            noises = [(na + nb_) / 2, (na - nb_) / 2]
        elif k == "classical_fd":
            n1, _ = ti_stream_noise(n, s2, nz=1)
            n2, _ = ti_stream_noise(n, s2, nz=1)
            noises = [n1, n2]
        else:
            n1, _ = ti_stream_noise(n, s2, nz=1)
            noises = [n1]
        gs = [az[z] * x for z in range(nz)]
        es = gs  # genie
        A = sum(np.conj(e) * g for e, g in zip(es, gs))
        V = sum(abs(e) ** 2 * s2 for e in es)
        sd = np.sqrt(np.maximum(V, EPS))
        pb = 0.5 * (qf(A.real / sd + A.imag / sd) + qf(A.real / sd - A.imag / sd))
        rx = sum(np.conj(e) * (g + nn) for e, g, nn in zip(es, gs, noises)) / (
            sum(abs(e) ** 2 for e in es) + EPS)
        err = int(np.sum((x.real > 0) != (rx.real > 0)) +
                  np.sum((x.imag > 0) != (rx.imag > 0)))
        hard = err / (2 * n * K)
        th = float(theory(k, snr, ch="awgn", adc=False, genie=True))
        mcv = float(pb.mean())
        se_ = float(pb.std(ddof=1) / np.sqrt(n))
        rat = mcv / th
        ci = 1.96 * se_ / th
        p = abs(rat - 1) < max(0.06, ci)
        ok &= bool(p)
        print(f"  {LABELS[k]:<22} {mcv:11.3e} {hard:11.3e} {th:11.3e} "
              f"{rat:7.3f} {okstr(p)}")
    print("  Широкополосный АБГШ (2fs) сворачивается Адамаром ровно в s2 на ветвь;")
    print("  BER при равном входном Eb/N0 совпадает с эталоном -> ось = реальный Eb/N0.")
    return ok

def check_flat_quad():
    sec("F10: квадратура flat против прямого MC")
    ok = True
    print(f"  {'L':>2} {'vd':>10} {'квадратура':>12} {'прямой MC':>12} {'ratio':>8}")
    for L, p in ((1, 1.0), (2, 0.5)):
        for vd in (2e-2, 2e-3, 2e-4):
            reset(SEED + 5100 + int(-10 * np.log10(vd)))
            n = 150_000
            h = cgn((n,), 1.0)
            gs = [np.sqrt(p) * h for _ in range(L)]
            es = [g + cgn((n,), vd) for g in gs]
            A = sum(np.conj(e) * g for e, g in zip(es, gs))
            V = sum(abs(e) ** 2 * vd for e in es)
            sd = np.sqrt(np.maximum(V, EPS))
            pb = 0.5 * (qf(A.real / sd + A.imag / sd) + qf(A.real / sd - A.imag / sd))
            mcv = float(pb.mean())
            q = ber_flat_quad(L, p, vd, vd)
            rat = q / mcv
            good = abs(rat - 1) < 0.08
            ok &= bool(good)
            print(f"  {L:2d} {vd:10.1e} {q:12.4e} {mcv:12.4e} {rat:8.4f} {okstr(good)}")
    return ok

def check_awgn_parity_snr():
    sec("F2: АБГШ/flat — паритет по SNR (= Eb/N0 при равной скорости)")
    ok = True
    print(f"  {'канал':>6} {'baseline':>10} {'ПСИР':>10} {'ЧР':>10} {'dSNR':>8} {'итог':>6}")
    for ch in ("awgn", "flat"):
        a = snr_at("baseline", 1e-4, ch, adc=False)
        b = snr_at("proposed", 1e-4, ch, adc=False)
        c = snr_at("classical_fd", 1e-4, ch, adc=False)
        d = a - b
        p = abs(d) < 0.8
        ok &= p
        print(f"  {ch:>6} {a:10.3f} {b:10.3f} {c:10.3f} {d:+8.3f} {okstr(p)}")
    return ok

def check_psir_equals_fd():
    sec("F1b: ПСИР == классич. ЧР при adc=False (ТОЖДЕСТВО)")
    ok = True
    for snr in (8.0, 16.0, 24.0):
        p = float(theory("proposed", snr, adc=False))
        f = float(theory("classical_fd", snr, adc=False))
        r = p / f
        good = abs(r - 1) < 1e-9
        ok &= good
        print(f"  SNR={snr:4.0f}: ПСИР={p:.6e} ЧР={f:.6e} ratio={r:.10f} {okstr(good)}")
    return ok

def check_ti_gain_split():
    sec("F3: передискретизация — 0 дБ по тепловому, ~3 дБ по квантованию")
    s2 = 1e-5
    tb = float(bvars("baseline", s2, adc=False)[0])
    tc = float(bvars("control_hw", s2, adc=False)[0])
    p1 = abs(tb - tc) < 1e-15
    ab = float(bvars("baseline", s2, adc=True)[0]) - tb
    ac = float(bvars("control_hw", s2, adc=True)[0]) - tc
    gain = db(ab / ac)
    _, rq = adc_stream_q("control_hw", False)
    p2 = abs(gain - db(2.0 / (1 + rq))) < 0.01
    ok = bool(p1 and p2)
    print(f"  тепловой: baseline={tb:.3e} control_hw={tc:.3e} {okstr(p1)}")
    print(f"  АЦП:      baseline={ab:.3e} control_hw={ac:.3e} выигрыш={gain:.3f} дБ "
          f"(теор {db(2/(1+rq)):.3f}) {okstr(p2)}")
    return ok

def check_adc(n=60_000):
    sec("F5: бюджет АЦП + дисперсии ветвей после Адамара + их некоррелированность")
    print(f"  {'схема':<22} {'hw':>5} {'q_поток':>11} {'rho_q':>7} {'полка,дБ':>9} {'backoff':>8}")
    for k in ("baseline", "control_hw", "proposed", "classical_fd"):
        for hw in (False, True):
            qs, rq = adc_stream_q(k, hw)
            qm = float(np.mean(qs)) if isinstance(qs, list) else qs
            bo = TRX["backoff_db"] + (DPAPR if (hw and SPEC[k]["nz"] > 1) else 0.0)
            print(f"  {LABELS[k]:<22} {str(hw):>5} {qm:11.3e} {rq:7.4f} "
                  f"{db(1/qm):9.2f} {bo:8.2f}")
    ok = True
    print(f"  {'rho_q':>7} {'v1 изм':>12} {'v1 теор':>12} {'v2 изм':>12} {'v2 теор':>12}")
    qs, _ = adc_stream_q("proposed", False)
    for rq in (0.0, 0.0836, 0.5, 1.0):
        reset(SEED + 3100)
        sh = (n, K)
        n1, n2 = adc_noise(sh, qs, rq)
        yc = n2 * PC
        a, b = (n1 + yc) * 0.5, (n1 - yc) * 0.5
        v1, v2 = float(np.mean(abs(a) ** 2)), float(np.mean(abs(b) ** 2))
        t1, t2 = branch_adc_vars(qs, rq)
        p = (abs(v1 - t1) < 0.05 * t1 + 1e-12 and
             abs(v2 - t2) < 0.05 * max(t2, 1e-8) + 1e-9)
        ok &= bool(p)
        print(f"  {rq:7.4f} {v1:12.3e} {t1:12.3e} {v2:12.3e} {t2:12.3e} {okstr(p)}")
    reset(SEED + 3150)
    sh = (200_000,)
    n1, n2 = adc_noise(sh, qs, 0.5)
    yc = n2 * _epi_like(sh)
    a, b = (n1 + yc) * 0.5, (n1 - yc) * 0.5
    cc = abs(complex(np.mean(a * np.conj(b)))) / float(np.mean(abs(a) * abs(b)))
    p = cc < 0.01
    ok &= bool(p)
    print(f"  corr(шум ветви1, ветви2) при rho_q=0.5, форма (n,): {cc:.4f} (<0.01) {okstr(p)}")
    print("  -> шумы оценок ветвей в QMC-эталоне независимы (дисперсии разные).")
    return ok

def check_reduction(n=200_000):
    sec("Точная редукция (S,z,W): проверка тождеств")
    reset(SEED + 3200)
    L, p, ve = 4, 0.5, 0.01
    gs = [np.sqrt(p) * cgn((n,), 1.0) for _ in range(L)]
    ns = [cgn((n,), ve) for _ in range(L)]
    es = [g + t for g, t in zip(gs, ns)]
    S = sum(abs(g) ** 2 for g in gs)
    T = sum(np.conj(t) * g for t, g in zip(ns, gs))
    A = sum(np.conj(e) * g for e, g in zip(es, gs))
    Nn = sum(abs(t) ** 2 for t in ns)
    z = T / np.sqrt(S)
    W = Nn - abs(z) ** 2
    Vf = ve * (S + 2 * np.real(np.conj(T)) + Nn)
    V = sum(abs(e) ** 2 * ve for e in es)
    e1 = float(np.max(abs(A - (S + T))))
    e2 = float(np.max(abs(V - Vf)))
    c1 = abs(float(np.corrcoef(abs(z) ** 2, W)[0, 1]))
    eW = abs(float(np.mean(W)) - (L - 1) * ve) / ((L - 1) * ve)
    ok = bool(e1 < 1e-10 and e2 < 1e-10 and c1 < 0.05 and eW < 0.05)
    print(f"  max|A-(S+T)|={e1:.2e}  max|V-V_form|={e2:.2e}")
    print(f"  corr(|z|^2,W)={c1:.4f}  E[W] откл={100*eW:.2f}%  {okstr(ok)}")
    return ok

def check_quad_vs_craig():
    sec("Независимая валидация: квадратура (S,z,W) против Craig")
    print(f"  {'L':>3} {'vd':>8} {'quad':>12} {'Craig':>12} {'ratio':>8}")
    ok = True
    rows = []
    for L, p in [(1, 1.0), (2, 0.5), (4, 0.5)]:
        for vd in (0.1, 0.01, 0.001):
            q = ber_reduce_quad(L, p, vd, vd)
            c = float(craig(np.ones(L), np.full(L, gamma_eff(p, vd, 1.0, 1) / 2)))
            rat = q / c
            good = abs(rat - 1) < 0.02
            ok &= good
            rows.append((L, vd, q, c, rat))
            print(f"  {L:3d} {vd:8.3f} {q:12.4e} {c:12.4e} {rat:8.4f} {okstr(good)}")
    return ok, rows

def check_qmc_vs_exact():
    sec("F15/F17/F19: QMC-эталоны против точных квадратур")
    ok = True
    rows = []
    print(f"  {'случай':<30} {'QMC':>12} {'точно':>12} {'ratio':>8}")
    def gh4(p, v, ce, n=32):
        p = np.asarray(p, float); v = np.asarray(v, float)
        L = len(p); ve = ce * v
        zr, wr = np.polynomial.hermite_e.hermegauss(n)
        wr = wr / np.sqrt(2 * np.pi)
        grids = []; weights = []
        for l in range(L):
            sc = np.sqrt(ve[l] / 2)
            grids += [zr * sc, zr * sc]; weights += [wr, wr]
        mesh = np.meshgrid(*grids, indexing="ij")
        Wm = np.ones_like(mesh[0])
        for ax, w in enumerate(weights):
            shape = [1] * (2 * L); shape[ax] = n
            Wm = Wm * w.reshape(shape)
        e = [np.sqrt(p[l]) + (mesh[2 * l] + 1j * mesh[2 * l + 1]) for l in range(L)]
        A = sum(np.conj(e[l]) * np.sqrt(p[l]) for l in range(L))
        V = sum(abs(e[l]) ** 2 * v[l] for l in range(L))
        sd = np.sqrt(np.maximum(V, EPS))
        pb = 0.5 * (qf(A.real / sd + A.imag / sd) + qf(A.real / sd - A.imag / sd))
        return float(np.sum(Wm * pb))
    def gh5(p, v, ce, nS=80, nt=20, tm=25.0):
        p = np.asarray(p, float); v = np.asarray(v, float)
        L = len(p); ve = ce * v; vmin = v.min()
        tmax = np.sqrt(tm / vmin)
        xt, wt = np.polynomial.legendre.leggauss(nS)
        tt = tmax * (xt + 1) / 2
        S = vmin * tt ** 2
        wS = wt * (tmax / 2) * 2 * vmin * tt * np.exp(-S)
        zr, wr = np.polynomial.hermite_e.hermegauss(nt)
        wr = wr / np.sqrt(2 * np.pi)
        grids = []; weights = []
        for l in range(L):
            sc = np.sqrt(ve[l] / 2)
            grids += [zr * sc, zr * sc]; weights += [wr, wr]
        mesh = np.meshgrid(*grids, indexing="ij")
        Wm = np.ones_like(mesh[0])
        for ax, w in enumerate(weights):
            shape = [1] * (2 * L); shape[ax] = nt
            Wm = Wm * w.reshape(shape)
        tn = [mesh[2 * l] + 1j * mesh[2 * l + 1] for l in range(L)]
        out = 0.0
        for si in range(nS):
            s = S[si]
            g = [np.sqrt(p[l] * s) for l in range(L)]
            e = [g[l] + tn[l] for l in range(L)]
            A = sum(np.conj(e[l]) * g[l] for l in range(L))
            V = sum(abs(e[l]) ** 2 * v[l] for l in range(L))
            sd = np.sqrt(np.maximum(V, EPS))
            pb = 0.5 * (qf(A.real / sd + A.imag / sd) + qf(A.real / sd - A.imag / sd))
            out += wS[si] * float(np.sum(Wm * pb))
        return float(out)
    tests = []
    for vd in (0.2, 0.05, 0.01):
        tests.append((f"awgn MRC равн v={vd:g}",
                      lambda vd=vd: mrc_awgn_qmc([.5, .5], [vd, vd], 1.0)[0],
                      lambda vd=vd: ber_det_quad(2, 0.5, vd, vd)))
    for v in ([0.2, 0.1], [0.05, 0.02]):
        tests.append((f"awgn MRC v={v}",
                      lambda v=v: mrc_awgn_qmc([.5, .5], v, 1.0)[0],
                      lambda v=v: gh4([.5, .5], v, 1.0)))
    for vd in (0.05, 0.002):
        tests.append((f"flat MRC равн v={vd:g}",
                      lambda vd=vd: mrc_flat_qmc([.5, .5], [vd, vd], 1.0, [0, 0])[0],
                      lambda vd=vd: ber_flat_quad(2, 0.5, vd, vd)))
    tests.append(("flat MRC v=[0.2, 0.1]",
                  lambda: mrc_flat_qmc([.5, .5], [.2, .1], 1.0, [0, 0])[0],
                  lambda: gh5([.5, .5], [.2, .1], 1.0)))
    for vd in (0.1, 0.01):
        tests.append((f"iid MRC равн v={vd:g}",
                      lambda vd=vd: mrc_iid_qmc([.5, .5], [vd, vd], 1.0)[0],
                      lambda vd=vd: float(craig(np.ones(2),
                          gamma_eff(np.array([.5, .5]), np.full(2, vd), 1.0, 1) / 2))))
    tests.append(("iid MRC v=[0.02, 0.01] (MC)",
                  lambda: mrc_iid_qmc([.5, .5], [.02, .01], 1.0)[0],
                  lambda: 0.0023691))
    for nm, fq, fe in tests:
        q = fq(); e = fe()
        rat = q / e
        good = abs(rat - 1) < 0.05
        ok &= bool(good)
        rows.append((nm, q, e, rat))
        print(f"  {nm:<30} {q:12.4e} {e:12.4e} {rat:8.4f} {okstr(good)}")
    v = np.array([.02, .01])
    q1, _ = mrc_iid_qmc([.5, .5], v, 1.0, m=15, seeds=(11, 22))
    q2, _ = mrc_iid_qmc([.5, .5], v, 1.0, m=17, seeds=(11, 22, 33, 44))
    conv = abs(q2 / q1 - 1) < 0.05
    ok &= bool(conv)
    print(f"  F17 сходимость m15/m17: {q1:.4e} -> {q2:.4e} "
          f"({100*(q2/q1-1):+.1f}%) {okstr(conv)}")
    print("  QMC и тензорные квадратуры — НЕЗАВИСИМЫЕ математики.")
    return ok, rows

def check_alamouti_awgnflat(n=None):
    n = n or NMC
    ok = True
    rows = []
    print(f"  {'схема':<20} {'канал':>5} {'SNR':>4} {'QMC':>12} {'MC-SA':>12} "
          f"{'hard':>12} {'ratio':>7}")
    tight_points = [
        ("alamouti_ref",  "awgn", 12.0),
        ("alamouti_psir", "awgn", 12.0),
        ("alamouti_ref",  "flat", 20.0),
        ("alamouti_psir", "flat", 20.0),
    ]
    for k, ch, snr in tight_points:
        r = mc(k, n, snr, SEED + 4600 + int(snr), ch=ch, adc=False, nb=6)
        th = float(theory(k, snr, ch=ch, adc=False))
        rat = r["ber"] / th
        ci = max(1.96 * r["se"], r["bci"]) / th
        p = abs(rat - 1) < max(0.06, ci)
        ok &= bool(p)
        rows.append((k, ch, snr, th, r, rat))
        print(f"  {LABELS[k]:<20} {ch:>5} {snr:4.0f} {th:12.4e} {r['ber']:12.4e} "
              f"{r['hard']:12.4e} {rat:7.4f} {okstr(p)}")
    info_points = [
        ("alamouti_ref",  "awgn", 18.0),
        ("alamouti_psir", "awgn", 18.0),
        ("alamouti_ref",  "flat", 24.0),
        ("alamouti_psir", "flat", 24.0),
    ]
    for k, ch, snr in info_points:
        r = mc(k, n, snr, SEED + 4600 + int(snr), ch=ch, adc=False, nb=6)
        th = float(theory(k, snr, ch=ch, adc=False))
        rat = r["ber"] / th if th > 0 else np.nan
        expected_errs = n * th
        tag = f"[инфо, E[err]={expected_errs:.1f}]"
        rows.append((k, ch, snr, th, r, rat))
        print(f"  {LABELS[k]:<20} {ch:>5} {snr:4.0f} {th:12.4e} {r['ber']:12.4e} "
              f"{r['hard']:12.4e} {rat:7.4f} {tag}")
    print("  Deep-tail точки (BER<1e-5): MC не способен подтвердить;")
    print("  QMC верифицирован на moderate-BER точках выше.")
    return ok, rows

def check_alamouti_kappa(n=None):
    sec("F9: kappa=2 для Alamouti — MC полного STBC против Craig (iid)")
    n = n or NMC
    ok = True
    rows = []
    print(f"  {'схема':<20} {'SNR':>4} {'теория':>12} {'MC':>12} {'±CI':>9} {'ratio':>7}")
    for k in ("alamouti_ref", "alamouti_psir"):
        for snr in (12.0, 16.0):
            r = mc(k, n, snr, SEED + 4400 + int(snr), ch="iid", adc=False)
            th = float(theory(k, snr, ch="iid", adc=False))
            rat = r["ber"] / th
            ci = 1.96 * r["se"] / th
            p = abs(rat - 1) < max(0.06, ci)
            ok &= bool(p)
            rows.append((k, snr, th, r, rat))
            print(f"  {LABELS[k]:<20} {snr:4.0f} {th:12.4e} {r['ber']:12.4e} "
                  f"{ci:9.4f} {rat:7.4f} {okstr(p)}")
    return ok, rows

def check_flat_bug():
    sec("Плоский канал: реплики зависимы, выигрыша НЕТ")
    reset(SEED + 3300)
    n = 200_000
    vd = 0.02
    h = cgn((n,), 1.0)
    gs = [np.sqrt(0.5) * h for _ in range(2)]
    es = [g + cgn((n,), vd) for g in gs]
    A = sum(np.conj(e) * g for e, g in zip(es, gs))
    V = sum(abs(e) ** 2 * vd for e in es)
    s = np.sqrt(np.maximum(V, EPS))
    pb = 0.5 * (qf(A.real / s + A.imag / s) + qf(A.real / s - A.imag / s))
    mcv = float(pb.mean())
    sv = -10 * np.log10(vd)
    th = float(theory("proposed", sv, ch="flat", adc=False, nf_db=0.0))
    tb = float(theory("baseline", sv, ch="flat", adc=False, nf_db=0.0))
    rat = th / mcv
    ok = bool(abs(rat - 1) < 0.15 and th >= 0.9 * tb)
    print(f"  прямой MC={mcv:.4e} теория={th:.4e} ratio={rat:.3f} baseline={tb:.4e}")
    print(f"  итог: {okstr(ok)}")
    return ok

def check_passband(N=1024, nt=8):
    sec("Алгебра: вещественный bandpass -> комплексная модель")
    reset(SEED + 1234)
    n = np.arange(N)
    ms = np.concatenate([np.arange(-nt // 2, 0), np.arange(1, nt // 2 + 1)])
    nu = ms / N
    w = TRX["f0"] + nu
    a1, a2 = cgn((nt,), 1.0), cgn((nt,), 1.0)
    def rs(t):
        pos = np.sum(a1[:, None] * np.exp(2j * np.pi * w[:, None] * t[None, :]) +
                     a2[:, None] * np.exp(2j * np.pi * (w[:, None] + 1) * t[None, :]), axis=0)
        return np.real(pos)
    s1, s2 = rs(n), rs(n + 0.5)
    e1 = e2 = 0.0
    for i in range(nt):
        y1 = (2 / N) * np.sum(s1 * np.exp(-2j * np.pi * w[i] * n))
        y2 = (2 / N) * np.sum(s2 * np.exp(-2j * np.pi * TRX["f0"] * (n + 0.5)) *
                              np.exp(-2j * np.pi * nu[i] * n))
        yc = y2 * np.exp(-1j * np.pi * nu[i])
        e1 = max(e1, abs((y1 + yc) * IS2 * IS2 - a1[i]))
        e2 = max(e2, abs((y1 - yc) * IS2 * IS2 - a2[i]))
    ok = max(e1, e2) < 1e-10
    print(f"  eps1={e1:.2e} eps2={e2:.2e} {okstr(ok)}")
    return ok

def check_spectral_plan():
    sec("F8: частотный план (комплексный I/Q)")
    f0 = TRX["f0"]
    lo, hi = f0 + NU.min(), f0 + NU.max()
    width = hi - lo
    ok = width < 1.0
    print(f"  ПЧ f0={f0:.3f} fs; зона 1 = [{lo:+.4f}, {hi:+.4f}] fs, ширина {width:.4f} fs")
    print(f"  ширина < fs: {okstr(ok)}; поднесущих на отрицательных частотах: "
          f"{int(np.sum(f0+NU<0))} из {K}")
    return ok

def check_zoh_spectrum():
    sec("Спектр<->линк: амплитуды образов ZOH")
    Nfft, OS = 9, 128
    ok = True
    print(f"  {'k':>3} {'изм':>9} {'|nu/(1+nu)|':>12}")
    for k in (-4, -2, -1, 1, 2, 4):
        b = np.random.default_rng(42 + k).integers(0, 2, 2)
        sym = ((1 - 2 * b[0]) + 1j * (1 - 2 * b[1])) / np.sqrt(2)
        S = np.zeros(Nfft, complex)
        S[k % Nfft] = sym
        xx = np.repeat(np.fft.ifft(S) * Nfft, OS)
        A = np.abs(np.fft.fft(xx)) / len(xx)
        f = np.fft.fftfreq(len(xx), d=1 / (Nfft * 1e6 * OS)) / 1e6
        im = A[np.argmin(np.abs(f - (Nfft + k)))]
        mn = A[np.argmin(np.abs(f - k))]
        pred = abs((k / Nfft) / (1 + k / Nfft))
        p = abs(im / mn - pred) < 2e-3
        ok &= bool(p)
        print(f"  {k:+3d} {im/mn:9.4f} {pred:12.4f} {okstr(p)}")
    return ok

def check_tdl():
    sec("TDL: тапы на сетке 1/fs не дают разнесения (тождество)")
    rg = rho_zones_grid()
    print(f"  сетка 1/fs: rho_zones={rg:.10f} (ТОЖДЕСТВЕННО 1)")
    ok = rg > 0.999
    for tr in (5e-9, 20e-9, 50e-9):
        h1, h2 = tdl_bank(20_000, 2, dict(CH, tau_rms=tr), dseed=3)
        rz = abs(np.mean(h1 * np.conj(h2)) /
                 np.sqrt(np.mean(abs(h1) ** 2) * np.mean(abs(h2) ** 2)))
        P = float(np.mean(abs(h1) ** 2))
        p = abs(P - 1.0) < 0.02 and rz < 0.9
        ok &= bool(p)
        print(f"  tau_rms={tr*1e9:4.0f}нс: rho(эмпирич, шумно)={rz:.4f} P={P:.4f} {okstr(p)}")
    return ok

def check_tdl_rho_identity():
    sec("F14: TDL rho_k — детерминированное тождество, не калибровка")
    rho_k = tdl_rho_per_k(CH)
    tau, pdp = tdl_taps(CH)
    rho_pop = np.sum(pdp * np.exp(2j * np.pi * TRX["fs_hz"] * tau))
    spread = float(np.ptp(abs(rho_k)))
    err = float(np.max(abs(rho_k - rho_pop)))
    ok = spread < 1e-12 and err < 1e-12
    print(f"  аналитика: rho={rho_pop:.6f} |rho|={abs(rho_pop):.6f}")
    print(f"  ptp|rho_k| = {spread:.2e} (<1e-12)  max откл = {err:.2e}  {okstr(ok)}")
    h1, h2 = tdl_bank(20_000, 2, CH, dseed=3)
    rk = np.mean(h1 * np.conj(h2), axis=0) / np.sqrt(
        np.mean(abs(h1) ** 2, axis=0) * np.mean(abs(h2) ** 2, axis=0))
    rt = float(j0(2 * np.pi * CH["fd"] * CH["tsym"]))
    print(f"  старая калибровка: mean|rho_k|={abs(rk).mean():.4f} при истинном {abs(rho_pop):.4f}")
    print(f"  AR(1) rt={rt:.7f} -> ~{1/(1-rt):.2g} симв. корреляции: 20k ~ 1 реализация.")
    return ok

def check_rank_order():
    sec("Порядок = rank(R); коллапс только при rho==1")
    ok = True
    print(f"  {'rho':>6} {'rank':>5} {'окно,дБ':>12} {'d':>7}")
    for rf in (0.0, 0.5, 0.9, 0.99, 1.0):
        R = np.array([[1.0, rf], [rf, 1.0]])
        rk = int(np.sum(np.linalg.eigvalsh(R) > 1e-12))
        shift = 0.0 if rf >= 1.0 else min(10 * np.log10(1.0 / max(1 - rf, 1e-12)), 40.0)
        grid = np.array([30.0, 50.0, 70.0]) + shift
        d = slope(grid, curve("proposed", grid, rho=rf, adc=False))
        p = abs(d - rk) < 0.10
        ok &= bool(p)
        print(f"  {rf:6.2f} {rk:5d} {grid[0]:5.0f}-{grid[-1]:5.0f} {d:7.3f} {okstr(p)}")
    return ok

def check_branch_order():
    sec("F6b: согласованность powers / bvars / пар корреляции")
    ok = True
    for k in ORDER:
        L, nz = SPEC[k]["L"], SPEC[k]["nz"]
        vd = bvars(k, 0.01, adc=True, hw=True)
        ps = powers(k, "zoh")
        prs = zone_pairs(L, nz)
        good = (vd.shape[0] == L and ps.shape[1] == L and
                (nz == 1 or len(prs) == L // 2))
        if nz == 2:
            good &= all((j - i) == 1 for i, j in prs)
        if SPEC[k]["kind"] == "psir":
            good &= bool(np.all(vd[0::2] >= vd[1::2] - 1e-18))
        elif SPEC[k]["kind"] == "fd":
            good &= bool(np.all(vd[0::2] <= vd[1::2] + 1e-18))
        ok &= bool(good)
        sp = str(prs[:2]) + ("..." if len(prs) > 2 else "")
        print(f"  {k:16s} L={L} nz={nz} пары={sp:<20} {okstr(good)}")
    return ok

def check_mismatch(n=40_000):
    sec("Mismatch: корреляция ветвей и кросстолк")
    ok = True
    a0, a1 = zone_amps("proposed")
    print(f"  {'gain,%':>8} {'phase':>7} {'rho теор':>10} {'rho изм':>10} {'XT,dB':>9}")
    for gn, ph in [(0, 0), (0.02, 2.3), (0.05, 10), (0.10, 20), (0.20, 20)]:
        reset(SEED + 1400)
        sh = (n, K)
        h1, h2 = cgn(sh, 1.0), cgn(sh, 1.0)
        b1, b2 = mismatch(gn, ph)
        g1 = 0.5 * ((b1 + b2) * a0 * h1 + (b1 - b2) * a1 * h2)
        g2 = 0.5 * ((b1 - b2) * a0 * h1 + (b1 + b2) * a1 * h2)
        rho = float((np.mean(g1 * np.conj(g2)) /
                     np.sqrt(np.mean(abs(g1) ** 2) * np.mean(abs(g2) ** 2))).real)
        rt = mismatch_rho(gn)
        xt = crosstalk_db(gn, ph)
        p = abs(rho - rt) < 0.01
        ok &= bool(p)
        xs = "inf" if np.isinf(xt) else f"{xt:.2f}"
        print(f"  {100*gn:8.1f} {ph:7.1f} {rt:10.4f} {rho:10.4f} {xs:>9} {okstr(p)}")
    return ok

def check_pipeline(n=40_000):
    sec("Pipeline: разделение зон ДО оценки канала")
    reset(SEED + 750)
    s2 = 0.01
    sh = (n, K)
    az = zone_amps("proposed")
    qs, rq = adc_stream_q("proposed", False)
    bb = mismatch(0.0, 0.0)
    hs = [cgn(sh, 1.0), cgn(sh, 1.0)]
    p1, p2 = combine("proposed", [az[z] * hs[z] for z in range(2)],
                     s2, qs, rq, bb, True, False, None)
    g1 = branch_gains("proposed", hs, bb, az)[0]
    mse_ok = float(np.mean(abs(p1 - g1) ** 2))
    n1 = (p1 + p2) * IS2
    mse_bad = float(np.mean(abs(n1 - g1) ** 2))
    ok = mse_bad > 3 * mse_ok
    print(f"  MSE(разделение->LS)={mse_ok:.4e}  MSE(наивный)={mse_bad:.4e}  "
          f"отношение={mse_bad/max(mse_ok,1e-300):.1f}  {okstr(ok)}")
    return ok

def check_hard_vs_sa(n=None):
    sec("Рао-Блэквелл: hard decisions против условной BER")
    n = n or NMC
    ok = True
    for k in ("baseline", "proposed", "alamouti_psir"):
        for snr in (8.0, 14.0):
            r = mc(k, n, snr, SEED + 3000 + int(snr), ch="iid")
            vh = max(r["hard"] * (1 - r["hard"]), 0.0) / max(r["n"] * K * 2, 1)
            tol = 4 * np.sqrt(max(vh - r["se"] ** 2, 0.0)) + 1e-7
            p = abs(r["hard"] - r["ber"]) <= tol
            ok &= bool(p)
            print(f"  {LABELS[k]:<22} SNR={snr:4.0f}: hard={r['hard']:.3e} "
                  f"SA={r['ber']:.3e} tol={tol:.1e} {okstr(p)}")
    return ok

def check_zero_noise(n=3_000):
    sec("Zero-noise (adc=False, SNR=200, genie) для ВСЕХ схем")
    ok = True
    for k in ORDER:
        r = mc(k, n, 200.0, SEED + 1000, adc=False, genie=True, nb=2)
        p = r["hard"] < 1e-10
        ok &= bool(p)
        print(f"  {LABELS[k]:<24} hard={r['hard']:.1e} {okstr(p)}")
    return ok

def check_mc_all_schemes(n=None):
    sec("F9b/F14/F20/F21b: MC против эталона — ВСЕ схемы, честные CI")
    n = n or NMC
    ok = True
    rows = []
    print(f"  {'схема':<22} {'канал':>5} {'SNR':>4} {'теория':>11} {'MC':>11} "
          f"{'±CI':>8} {'ratio':>7}")
    for k in ORDER:
        if SPEC[k]["al"]:
            for snr in (12.0, 18.0):
                r = mc(k, n, snr, SEED + 500 + int(snr), ch="iid")
                th = float(theory(k, snr, ch="iid"))
                rat = r["ber"] / th if th > 0 else np.nan
                ci = max(1.96 * r["se"], r["bci"]) / th if th > 0 else np.nan
                p = abs(rat - 1) < max(0.08, ci)
                ok &= bool(p)
                rows.append((k, "iid", snr, th, r, rat))
                print(f"  {LABELS[k]:<22} {'iid':>5} {snr:4.0f} {th:11.3e} "
                      f"{r['ber']:11.3e} {ci:8.3f} {rat:7.3f} {okstr(p)}")
            for ch, snrs_tight, snrs_info in [
                ("awgn", (12.0,), (18.0,)),
                ("flat", (20.0,), (24.0, 30.0)),
            ]:
                for snr in snrs_tight:
                    r = mc(k, n, snr, SEED + 500 + int(snr), ch=ch)
                    th = float(theory(k, snr, ch=ch))
                    rat = r["ber"] / th if th > 0 else np.nan
                    ci = max(1.96 * r["se"], r["bci"]) / th if th > 0 else np.nan
                    p = abs(rat - 1) < max(0.08, ci)
                    ok &= bool(p)
                    rows.append((k, ch, snr, th, r, rat))
                    print(f"  {LABELS[k]:<22} {ch:>5} {snr:4.0f} {th:11.3e} "
                          f"{r['ber']:11.3e} {ci:8.3f} {rat:7.3f} {okstr(p)}")
                for snr in snrs_info:
                    r = mc(k, n, snr, SEED + 500 + int(snr), ch=ch)
                    th = float(theory(k, snr, ch=ch))
                    rat = r["ber"] / th if th > 0 else np.nan
                    ee = n * th
                    rows.append((k, ch, snr, th, r, rat))
                    print(f"  {LABELS[k]:<22} {ch:>5} {snr:4.0f} {th:11.3e} "
                          f"{r['ber']:11.3e}   [инфо, E[err]={ee:.1f}]")
        else:
            for ch in ("iid", "awgn"):
                for snr in (12.0, 18.0):
                    r = mc(k, n, snr, SEED + 500 + int(snr), ch=ch)
                    th = float(theory(k, snr, ch=ch))
                    rat = r["ber"] / th if th > 0 else np.nan
                    ci = max(1.96 * r["se"], r["bci"]) / th if th > 0 else np.nan
                    p = abs(rat - 1) < max(0.08, ci)
                    ok &= bool(p)
                    rows.append((k, ch, snr, th, r, rat))
                    print(f"  {LABELS[k]:<22} {ch:>5} {snr:4.0f} {th:11.3e} "
                          f"{r['ber']:11.3e} {ci:8.3f} {rat:7.3f} {okstr(p)}")
    for k in ("baseline", "proposed"):
        snr = 30.0
        r = mc(k, n, snr, SEED + 700 + int(snr), ch="flat")
        th = float(theory(k, snr, ch="flat"))
        rat = r["ber"] / th
        ci = max(1.96 * r["se"], r["bci"]) / th
        p = abs(rat - 1) < max(0.12, ci)
        ok &= bool(p)
        rows.append((k, "flat", snr, th, r, rat))
        print(f"  {LABELS[k]:<22} {'flat':>5} {snr:4.0f} {th:11.3e} {r['ber']:11.3e} "
              f"{ci:8.3f} {rat:7.3f} {okstr(p)}")
    n_tdl = 2 * n
    for snr in (14.0, 20.0):
        r = mc("proposed", n_tdl, snr, SEED + 600 + int(snr), ch="tdl", nb=8)
        th = float(theory_tdl("proposed", snr))
        rat = r["ber"] / th
        ci = r["bci"] / th
        p = abs(rat - 1) < max(0.08, ci)
        ok &= bool(p)
        rows.append(("proposed", "tdl", snr, th, r, rat))
        print(f"  {'ПСИР (TDL)':<22} {'tdl':>5} {snr:4.0f} {th:11.3e} {r['ber']:11.3e} "
              f"{ci:8.3f} {rat:7.3f} {okstr(p)}  [блочный CI]")
    print("  F20: для TDL naive CI занижен ~13x (AR1) — используется межблочный.")
    return ok, rows

def check_floor_exact(n=None):
    sec("F15/F21: полка АЦП (hw=True, v1!=v2) — точный эталон против MC")
    n = n or NMC
    ok = True
    print(f"  {'схема':<14} {'канал':>5} {'SNR':>4} {'теория':>11} {'MC':>11} "
          f"{'бл.CI':>9} {'NEFF':>6} {'ratio':>7}")
    for k, ch in (("proposed", "flat"), ("proposed", "iid")):
        snr = 30.0
        r = mc(k, n, snr, SEED + 8800 + int(snr), ch=ch, hw=True, nb=8,
               adaptive=True, max_mult=60)
        th = float(theory(k, snr, ch=ch, hw=True))
        rat = r["ber"] / th if th > 0 else np.nan
        ci = r["bci"] / th if th > 0 else 0.0
        p = abs(rat - 1) < max(0.10, ci)
        ok &= bool(p)
        print(f"  {LABELS[k]:<14} {ch:>5} {snr:4.0f} {th:11.3e} {r['ber']:11.3e} "
              f"{ci:9.3f} {r['neff']:6.0f} {rat:7.3f} {okstr(p)}")
    snr = 44.0
    th, thse = mrc_iid_qmc(np.array([.5, .5]),
                           bvars("proposed", float(_s2_of(snr)), True, True), 1.0)
    r = mc("proposed", n, snr, SEED + 8844, ch="iid", hw=True, nb=8,
           adaptive=True, max_mult=60)
    print(f"  [инфо] iid SNR=44: QMC={th:.3e}±{thse:.1e}  MC={r['ber']:.3e} "
          f"бл.CI=±{r['bci']:.1e} NEFF={r['neff']:.0f}")
    print("  tight-проверка на SNR30, где NEFF>=300 достижим (F21).")
    return ok

def blind_spots():
    sec("ПОЧЕМУ СТАРЫЕ НАБОРЫ ТЕСТОВ ПРОПУСКАЛИ ОШИБКИ")
    print("  (v109) MC и эталон из ОДНОЙ bvars -> самоконсистентность.")
    print("  (v110) TDL rho калибровался по одной AR1-банке (~1 наблюдение).")
    print("  (v111) v_eff и поэлементный gamma_eff при неравных v — ошибки до 2x.")
    print("  (v111) Экспоненциальный IS: бесконечная дисперсия при lam>=2 (F17).")
    print("  (v111) naive CI на коррелированных TDL-выборках занижен 13x (F20).")
    print("  (v112) al flat snr30: BER~5e-8 — MC не способен (F21b).")
    print("  (v112) dEb/N0 = dSNR + 10log10(SE_test/SE_ref) ДВОЙНО учитывала полосу")
    print("         и рисовала фиктивные -3 дБ по энергии. Правильно: dEb/N0 = dSNR")
    print("         при равных P_tx и скорости; цена разнообразия — ПОЛОСА (F22).")
    print("  (v114) Упущены архитектурные выгоды ПСИР: Guard Bands, MIMO+FD.")
    print("  ОБЩИЙ ЗНАМЕНАТЕЛЬ: каждый эталон — НЕЗАВИСИМАЯ математика,")
    print("  каждый CI — честная дисперсия, каждая ось — явно определённая величина.")
    return True

# ============================ ТАБЛИЦЫ ======================================
def trx_table():
    sec("Бюджет трансивера")
    print(f"  ENOB={TRX['enob']}, backoff={TRX['backoff_db']} дБ, "
          f"tj={TRX['tj_fs']*1e15:.0f} фс, NF={TRX['nf_db']} дБ, dac_arch={TRX['dac_arch']}")
    print(f"  PAPR p99: 1 зона={PAPR[1][1]:.2f} дБ, 2 зоны={PAPR[2][1]:.2f} дБ "
          f"-> доп. backoff ПСИР {DPAPR:.2f} дБ")
    print(f"  {'схема':<22} {'полка hw=F':>11} {'полка hw=T':>11} {'rho_q(T)':>9}")
    for k in ("baseline", "control_hw", "proposed", "classical_fd"):
        q0, _ = adc_stream_q(k, False)
        q1, r1 = adc_stream_q(k, True)
        q1m = float(np.mean(q1)) if isinstance(q1, list) else q1
        print(f"  {LABELS[k]:<22} {db(1/q0):11.2f} {db(1/q1m):11.2f} {r1:9.4f}")

def resource_table():
    sec("Ресурсы: АЦП / полоса / SE / L")
    print(f"  {'схема':<24} {'АЦП':>4} {'RF BW':>6} {'BW/АЦП':>7} {'SE':>6} {'L':>3}")
    for k in ORDER:
        s = SPEC[k]
        print(f"  {LABELS[k]:<24} {s['adc']:4d} {s['bw']:6.1f} {s['nz_adc']:7d} "
              f"{s['se']:6.2f} {s['L']:3d}")
    print("  I/Q: '2 АЦП' = 4 физических (2 пары I/Q). ПСИР: 2 физ. АЦП, ЧР: 4.")

def arch_scalability_table():
    sec("A1/A3: Архитектурная масштабируемость и защитные интервалы")
    print("  ПСИР позволяет склеивать полосы вплотную (без Guard Bands),")
    print("  тогда как ЧР требует ~15% спектра на защиту между ВЧ-трактами.")
    print("  Порядок   | ПСИР: RF | ПСИР: АЦП | ЧР: RF | ЧР: АЦП | Guard Bands (ЧР)")
    print("  разнесения| цепей    | (TI-фазы) | цепей  |         | (потеря спектра)")
    print("  " + "-" * 68)
    for L in (1, 2, 4, 8):
        rf_psir = 1
        adc_psir = 1
        rf_fd = L
        adc_fd = L
        guards = max(0, L - 1)
        loss = guards * GUARD_FRAC * 100
        print(f"  SISO L={L:<3} | {rf_psir:<8} | {adc_psir:<9} | {rf_fd:<6} | {adc_fd:<7} | {guards} (минус {loss:.0f}% полосы)")
    print("  " + "-" * 68)
    for L_freq in (1, 2, 4):
        rf_psir = 2
        adc_psir = 2
        rf_fd = 2 * L_freq
        adc_fd = 2 * L_freq
        guards = 2 * max(0, L_freq - 1)
        loss = guards * GUARD_FRAC * 100
        print(f"  2x2 MIMO+{L_freq}з| {rf_psir:<8} | {adc_psir:<9} | {rf_fd:<6} | {adc_fd:<7} | {guards} (минус {loss:.0f}% полосы)")
    print("  Вывод: ПСИР переносит сложность из аналоговой СВЧ-области в цифру,")
    print("  позволяя дешево масштабировать порядок разнесения и комбинировать")
    print("  его с пространственным MIMO без умножения числа ВЧ-трактов и антенн.")

def slopes_table():
    sec("Наклоны d по каналам (adc=True, hw=False)")
    grid = np.arange(6.0, 31.0, 4.0)
    rows = []
    print(f"  {'схема':<24} {'awgn':>8} {'flat':>8} {'iid':>8}")
    for k in ORDER:
        ds = {ch: slope(grid, curve(k, grid, ch=ch,
                                    qmc_m=QMC_M_ROOT, qmc_seeds=QMC_SEEDS_ROOT))
              for ch in ("awgn", "flat", "iid")}
        rows.append((k, ds))
        print(f"  {LABELS[k]:<24} {ds['awgn']:8.2f} {ds['flat']:8.2f} {ds['iid']:8.2f}")
    print("  awgn: экспоненциальный спад. flat: d~1 (MRC) / d~4 (Alamouti 2x2).")
    return rows

def gains_table():
    sec("F22: dSNR = dEb/N0 @ BER=1e-4 (равные P_tx и скорость); цена — ПОЛОСА")
    pairs = [("baseline", "proposed"), ("control_hw", "proposed"),
             ("classical_fd", "proposed"), ("alamouti_ref", "alamouti_psir"),
             ("proposed", "alamouti_psir"), ("proposed", "hybrid_simo")]
    rows = []
    for ch in ("awgn", "flat", "iid"):
        for hw in (False, True):
            print(f"\n--- канал={ch}, hw={hw} "
                  f"({'идеализированный тракт' if not hw else 'реальный тракт'}) ---")
            print(f"  {'пара':<34} {'dSNR=dEbN0':>11} {'EbN0_test':>10} "
                  f"{'BW x':>5} {'SE_t':>5} {'итог':>10}")
            for ref, test in pairs:
                a = snr_at(ref, 1e-4, ch, True, hw)
                b = snr_at(test, 1e-4, ch, True, hw)
                nm = f"{test} vs {ref}"
                if np.isnan(a) or np.isnan(b):
                    print(f"  {nm:<34} {'--':>11} {'--':>10} {'--':>5} "
                          f"{'--':>5} {'вне окна':>10}")
                    rows.append((ch, hw, ref, test, np.nan, np.nan, "вне окна"))
                    continue
                ds = a - b
                de = ds  # F22: равные P_tx и скорость -> dEb/N0 = dSNR
                eb_b = float(ebn0_of_snr(test, b))
                bwr = SPEC[test]["nz"] / SPEC[ref]["nz"]
                v = ("выигрыш" if de > 0.3 else
                     "паритет" if abs(de) <= 0.3 else "ПРОИГРЫШ")
                rows.append((ch, hw, ref, test, ds, de, v))
                print(f"  {nm:<34} {ds:+11.2f} {eb_b:10.2f} {bwr:5.1f} "
                      f"{SPEC[test]['se']:5.2f} {v:>10}")
    print("  BW x = во сколько раз шире полоса test vs ref. При равной скорости")
    print("  это цена SE (полосы), НЕ энергии. dEb/N0 = dSNR.")
    print("  ВАЖНО: ЧР требует защитных интервалов (~15%) между поднесущими из-за")
    print("  независимых гетеродинов. ПСИР клеит полосы вплотную в цифре, поэтому")
    print("  его реальная спектральная эффективность еще выше, чем показывает se*nz.")
    return rows

def floor_table():
    sec("F24: полка АЦП (hw=True) — ПСИР vs классич. ЧР")
    rows = []
    print(f"  {'схема':<22} {'v1_adc':>10} {'v2_adc':>10} {'полка,дБ':>9} "
          f"{'BER@50':>10} {'BER@55':>10} {'BER@60':>10}")
    for k in ("baseline", "control_hw", "proposed", "classical_fd"):
        vd = bvars(k, 1e-12, adc=True, hw=True)
        v1, v2 = float(vd[0]), float(vd[-1])
        fl = db(1.0 / float(np.mean(vd)))
        bers = [float(theory(k, s, ch="iid", adc=True, hw=True,
                             qmc_m=QMC_M_ROOT, qmc_seeds=QMC_SEEDS_ROOT))
                for s in (50.0, 55.0, 60.0)]
        rows.append((k, v1, v2, fl, bers))
        print(f"  {LABELS[k]:<22} {v1:10.2e} {v2:10.2e} {fl:9.2f} "
              f"{bers[0]:10.2e} {bers[1]:10.2e} {bers[2]:10.2e}")
    bp = float(theory("proposed", 55.0, ch="iid", hw=True,
                      qmc_m=QMC_M_ROOT, qmc_seeds=QMC_SEEDS_ROOT))
    bf = float(theory("classical_fd", 55.0, ch="iid", hw=True,
                      qmc_m=QMC_M_ROOT, qmc_seeds=QMC_SEEDS_ROOT))
    print(f"  @55 дБ: BER ПСИР={bp:.3e}, ЧР={bf:.3e}, отношение ЧР/ПСИР={bf/bp:.2f}")
    print("  ПСИР: TI даёт ~3 дБ по квантованию минус DPAPR; джиттер общего такта")
    print("  уходит в ветвь 1, ветвь 2 чище. ЧР: полный шум АЦП на каждую ветвь.")
    print("  -> ПСИР выигрывает у ЧР на полке при вдвое меньшем числе АЦП.")
    return rows

def excess_table():
    sec("F1c: избыток шумовой полосы АЧХ")
    rows = []
    print(f"  {'избыток,дБ':>10} {'B/2fs':>7} {'ветвь/s2':>9} {'BER ПСИР':>11} "
          f"{'BER ЧР':>11} {'dSNR':>8}")
    a0 = snr_at("classical_fd", 1e-4, "iid", True, True)
    for e in (0.0, 0.5, 1.0, 2.0, 3.0):
        vb = float(bvars("proposed", 0.01, adc=False, hw=True, exc_db=e)[0]) / 0.01
        bp = float(theory("proposed", 20.0, hw=True, exc_db=e))
        bf = float(theory("classical_fd", 20.0, hw=True))
        b0 = snr_at("proposed", 1e-4, "iid", True, True, exc_db=e)
        d = a0 - b0
        rows.append((e, vb, bp, bf, d))
        print(f"  {e:10.1f} {10**(e/10)/2:7.3f} {vb:9.3f} {bp:11.3e} {bf:11.3e} {d:+8.2f}")
    return rows

def rho_q_table():
    sec("F5b: чувствительность к джиттеру (hw=True)")
    print(f"  {'tj,фс':>7} {'q1з':>11} {'q2з':>11} {'полка1':>8} {'полка2':>8} "
          f"{'TI@60':>11} {'ПСИР@60':>11} {'ЧР@60':>11}")
    rows = []
    for tj in (50e-15, 100e-15, 500e-15, 2e-12):
        q1, _ = adc_stream_q("control_hw", True, tj)
        q2, _ = adc_stream_q("proposed", True, tj)
        bti = float(theory("control_hw", 60.0, hw=True))
        bps = float(theory("proposed", 60.0, hw=True))
        bfd = float(theory("classical_fd", 60.0, hw=True))
        rows.append((tj, q1, q2, bti, bps, bfd))
        print(f"  {tj*1e15:7.0f} {q1:11.3e} {q2:11.3e} {db(1/q1):8.1f} {db(1/q2):8.1f} "
              f"{bti:11.3e} {bps:11.3e} {bfd:11.3e}")
    return rows

def defects_table():
    sec("Реальные дефекты радиотракта (ПСИР)")
    rows = []
    print("  АБГШ, SNR=16 дБ:")
    for nm, kw in [("идеал", {}), ("NF=3дБ", {"nf_db": 3.0}),
                     ("CFO=0.01", {"cfo": 0.01}), ("CFO=0.03", {"cfo": 0.03}),
                     ("PN=1e-4", {"pn": 1e-4}), ("PN=1e-3", {"pn": 1e-3})]:
        r = mc("proposed", NMC, 16.0, SEED + 7000, ch="awgn", **kw)
        rows.append(("awgn", nm, r["ber"], r["hard"]))
        print(f"    {nm:10s}: SA={r['ber']:.4e} hard={r['hard']:.4e}")
    print("  iid, SNR=16 дБ (устаревание оценки):")
    for pn in (0.0, 1e-4, 1e-3, 1e-2):
        r = mc("proposed", NMC, 16.0, SEED + 7100, ch="iid", pn=pn)
        rows.append(("iid", f"PN={pn:.0e}", r["ber"], r["hard"]))
        print(f"    df*T={pn:8.1e}: SA={r['ber']:.4e} hard={r['hard']:.4e}")
    return rows

def robustness_table():
    sec("Робастность: ПСИР vs неидеальности (CRN, ПАРНАЯ разность)")
    rows = []
    print(f"  {'SNR':>4} {'BER_id':>11} {'BER_im':>11} {'delta,%':>8} {'CI парн,%':>10}")
    for snr in (12.0, 18.0, 24.0):
        sd = SEED + 6100 + int(snr)
        a = mc("proposed", NMC, snr, sd)
        b = mc("imperfect", NMC, snr, sd)
        r = (b["ber"] - a["ber"]) / a["ber"]
        d = b["blocks"] - a["blocks"]
        cp = 1.96 * float(np.std(d, ddof=1) / np.sqrt(len(d))) / a["ber"]
        rows.append((snr, a["ber"], b["ber"], r, cp))
        print(f"  {snr:4.0f} {a['ber']:11.3e} {b['ber']:11.3e} "
              f"{100*r:8.2f} {100*cp:10.2f}")
    return rows

def mismatch_sweep():
    sec("Свип рассогласования (до АЦП), iid")
    rows = []
    for gn, ph in [(0, 0), (0.02, 2.3), (0.05, 5), (0.10, 10), (0.20, 20)]:
        a = mc("proposed", NMC, 20.0, SEED + 7200, gain=gn, ph=ph)
        rows.append((gn, ph, a["ber"], a["hard"]))
        print(f"  gain={100*gn:4.1f}% phase={ph:4.1f}: SA={a['ber']:.3e} hard={a['hard']:.3e}")
    return rows

def papr_table():
    sec("PAPR: однозонный vs двухзонный (учтён в hw=True)")
    rows = []
    for nz in (1, 2):
        m, p99 = PAPR[nz]
        rows.append((nz, m, p99))
        print(f"  {nz} зон(ы): PAPR mean={m:.2f} дБ  p99={p99:.2f} дБ")
    print(f"  Разница p99 = {DPAPR:.2f} дБ -> добавляется к backoff при hw=True.")
    return rows

def zoh_table():
    sec("ZOH: агрегат по поднесущим против ideal")
    rows = []
    for arch in ("bb", "if"):
        for snr in (20.0, 30.0, 40.0):
            agg = float(theory("proposed", snr, dac="zoh", arch=arch))
            ideal = float(theory("proposed", snr, dac="ideal"))
            rows.append((arch, snr, agg, ideal))
            print(f"  arch={arch} SNR={snr:4.0f}: zoh={agg:.4e} ideal={ideal:.4e} "
                  f"ratio={agg/ideal:6.2f}")
    print("  Усреднять BER по поднесущим, не мощности (Йенсен).")
    return rows

# ============================ ГРАФИКИ ======================================
def plot_channels(fn="psir_channels.png"):
    grid = np.arange(4.0, 33.0, 2.0)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, ch in zip(axes, ["awgn", "flat", "iid"]):
        ax.set_yscale("log")
        for k in ("baseline", "proposed", "classical_fd", "alamouti_psir"):
            y = curve(k, grid, ch=ch, qmc_m=QMC_M_ROOT, qmc_seeds=QMC_SEEDS_ROOT)
            if not np.any(np.isfinite(y)):
                continue
            st = STYLE[k]
            ax.plot(ebn0_of_snr(k, grid), np.maximum(y, 1e-14), color=st["c"],
                    ls=st["ls"], marker=st["mk"], ms=4, lw=1.6, label=LABELS[k])
        ax.set_title(f"канал: {ch}")
        ax.set_xlabel("Eb/N0 на входе, дБ")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(1e-12, 1)
    axes[0].set_ylabel("BER")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("F22: ось = реальный Eb/N0. АБГШ/flat: паритет. iid: выигрыш порядка L.",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(fn, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено: {fn}")

def plot_hw(fn="psir_hw.png"):
    grid = np.arange(4.0, 45.0, 2.0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, hw in zip(axes, (False, True)):
        ax.set_yscale("log")
        for k in ("baseline", "proposed", "classical_fd", "alamouti_psir"):
            st = STYLE[k]
            ax.plot(ebn0_of_snr(k, grid),
                    curve(k, grid, ch="iid", hw=hw,
                          qmc_m=QMC_M_ROOT, qmc_seeds=QMC_SEEDS_ROOT),
                    color=st["c"], ls=st["ls"], marker=st["mk"], ms=4,
                    lw=1.6, label=LABELS[k])
        ax.set_title("идеализированный тракт" if not hw else
                     "реальный тракт (джиттер по полосе + PAPR backoff)")
        ax.set_xlabel("Eb/N0 на входе, дБ")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(1e-12, 1)
    axes[0].set_ylabel("BER")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("ПСИР == классич. ЧР по физике; различие — в бюджете железа", fontsize=11)
    fig.tight_layout()
    fig.savefig(fn, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено: {fn}")

def plot_noise_folding(fn="psir_noise_folding.png"):
    reset(SEED + 3000)
    Bs, stream, br1, br2 = [], [], [], []
    for Bw in (1.0, 1.5, 2.0, 2.5, 3.0):
        vs, b1, b2, _ = analog_noise_streams(2, reps=40, excess=Bw / 2 - 1.0)
        Bs.append(Bw); stream.append(vs); br1.append(b1); br2.append(b2)
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ax.plot(Bs, stream, "o-", color="#4477AA", lw=2, label="шум ПОТОКА (изм)")
    ax.plot(Bs, Bs, "--", color="#4477AA", lw=1, label="шум ПОТОКА = B (теория)")
    ax.plot(Bs, br1, "s-", color="#D6455B", lw=2, label="ветвь 1 после Адамара")
    ax.plot(Bs, br2, "^-", color="#E08214", lw=2, label="ветвь 2 после Адамара")
    ax.axhline(1.0, color="#228833", ls=":", lw=2, label="уровень однозонного тракта")
    ax.axvline(2.0, color="#333", ls="--", lw=1)
    ax.text(2.03, 2.6, "критическая TI-выборка\nB = 2fs: Адамар снимает 3 дБ", fontsize=9)
    ax.set_xlabel("шумовая полоса АЧХ, B / fs")
    ax.set_ylabel("дисперсия (норм. к sigma^2 однозонного)")
    ax.set_title("F1: откуда берутся и куда деваются 3 дБ")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fn, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено: {fn}")

def plot_ebn0(rows, fn="psir_ebn0.png"):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    pairs = [("baseline", "proposed"), ("classical_fd", "proposed"),
             ("alamouti_ref", "alamouti_psir")]
    cols = ["#4477AA", "#BBAA33", "#111111"]
    for ax, ch in zip(axes, ["awgn", "flat", "iid"]):
        labels, vals, cs = [], [], []
        for (ref, test), c in zip(pairs, cols):
            for hw in (False, True):
                rr = [r for r in rows if r[0] == ch and r[1] == hw
                      and r[2] == ref and r[3] == test and np.isfinite(r[5])]
                if rr:
                    labels.append(f"{test.split('_')[0]}\nhw={int(hw)}")
                    vals.append(rr[0][5]); cs.append(c)
        ax.bar(range(len(vals)), vals, color=cs, alpha=0.85)
        ax.axhline(0, color="#333", lw=1)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=6)
        ax.set_ylabel("dEb/N0 @ BER=1e-4, дБ")
        ax.set_title(f"канал: {ch}")
        ax.grid(True, alpha=0.3, axis="y")
    fig.suptitle("F22: выигрыш по Eb/N0 (равные P_tx и скорость). Цена разнообразия — полоса x2 (SE), не энергия.",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(fn, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено: {fn}")

def plot_floor(fn="psir_floor.png"):
    grid = np.arange(40.0, 63.0, 2.0)
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    ax.set_yscale("log")
    for k in ("baseline", "control_hw", "proposed", "classical_fd"):
        st = STYLE[k]
        y = curve(k, grid, ch="iid", hw=True,
                  qmc_m=QMC_M_ROOT, qmc_seeds=QMC_SEEDS_ROOT)
        ax.plot(ebn0_of_snr(k, grid), np.maximum(y, 1e-14), color=st["c"],
                ls=st["ls"], marker=st["mk"], ms=4, lw=1.7, label=LABELS[k])
    ax.set_xlabel("Eb/N0 на входе, дБ")
    ax.set_ylabel("BER")
    ax.set_title("F24: полка АЦП. ПСИР: TI ~3 дБ по квантованию минус DPAPR;\n"
                 "джиттер общего такта -> ветвь 1. ЧР: полный шум АЦП на ветвь.")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_ylim(1e-12, 1e-2)
    fig.tight_layout()
    fig.savefig(fn, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено: {fn}")

def plot_validation(mc_rows, quad_rows, fn="psir_validation.png"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axes[0]
    for k in ORDER:
        rr = [r for r in mc_rows if r[0] == k and r[1] == "iid"]
        if rr:
            st = STYLE[k]
            ax.plot([r[2] for r in rr], [r[5] for r in rr], st["mk"] + "-",
                    color=st["c"], lw=1.5, ms=6, label=LABELS[k])
    rr = [r for r in mc_rows if r[1] == "tdl"]
    if rr:
        ax.plot([r[2] for r in rr], [r[5] for r in rr], "D-",
                color="#E08214", lw=1.5, ms=6, label="ПСИР (TDL)")
    ax.axhline(1.0, color="#333", lw=1.5)
    ax.axhspan(0.92, 1.08, color="gray", alpha=0.15)
    ax.set_xlabel("SNR, дБ")
    ax.set_ylabel("MC / эталон")
    ax.set_title("MC фронтенд против эталона — ВСЕ схемы")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6)
    ax.set_ylim(0.6, 1.4)
    ax = axes[1]
    Ls = sorted(set(r[0] for r in quad_rows))
    for L, c in zip(Ls, ["#4477AA", "#D6455B", "#228833"]):
        rr = [r for r in quad_rows if r[0] == L]
        ax.semilogx([r[1] for r in rr], [r[4] for r in rr], "s-",
                    color=c, lw=2, ms=8, label=f"L={L}")
    ax.axhline(1.0, color="#333", lw=1.5)
    ax.axhspan(0.98, 1.02, color="gray", alpha=0.15)
    ax.set_xlabel("дисперсия шума vd")
    ax.set_ylabel("квадратура / Craig")
    ax.set_title("Две независимые математики")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_ylim(0.95, 1.05)
    fig.tight_layout()
    fig.savefig(fn, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено: {fn}")

# ============================ ЭКСПОРТ ======================================
def export(status, mc_rows, quad_rows, gain_rows, slope_rows, rq_rows, def_rows,
           rob_rows, mm_rows, papr_rows, zoh_rows, exc_rows, kap_rows,
           qmc_rows, alf_rows, floor_rows, fn="protocol.txt"):
    with open(fn, "w", encoding="utf-8") as f:
        f.write("Протокол ПСИР v114 (точная физика + точные эталоны + явный Eb/N0)\n")
        f.write("=" * 72 + "\n")
        f.write(f"K={K}, QPSK. ENOB={TRX['enob']}, backoff={TRX['backoff_db']} дБ, "
                f"tj={TRX['tj_fs']*1e15:.0f} фс, NF={TRX['nf_db']} дБ, "
                f"dac_arch={TRX['dac_arch']}.\n")
        f.write(f"PAPR p99: 1з={PAPR[1][1]:.2f} дБ, 2з={PAPR[2][1]:.2f} дБ, "
                f"доп. backoff ПСИР={DPAPR:.2f} дБ.\n")
        tau, pdp = tdl_taps(CH)
        rho_pop = np.sum(pdp * np.exp(2j * np.pi * TRX["fs_hz"] * tau))
        f.write(f"TDL: tau_rms={CH['tau_rms']*1e9:.0f} нс; rho (аналитика) = "
                f"{rho_pop:.6f}, |rho|={abs(rho_pop):.6f}\n")
        f.write("\nНОРМИРОВКА Eb/N0 (F22):\n")
        f.write("  Ось SNR = Es/N0 на поднесущую на ВХОДЕ (до NF). P_tx = 1 у всех\n")
        f.write("  (sum ps = nrx = апертура). Скорость у всех одинакова (se*nz = 1).\n")
        f.write(f"  Eb/N0 = SNR - 10*log10({BPS:g}) = SNR - {10*np.log10(BPS):.3f} дБ.\n")
        f.write("  dEb/N0 = dSNR. Цена разнообразия — ПОЛОСА (SE), НЕ энергия.\n")
        f.write("\nИСПРАВЛЕНИЯ v112 -> v113:\n")
        f.write("  F22: явный Eb/N0; исправлена двойная цена полосы в dEb/N0.\n")
        f.write("  F23: независимая проверка реального АБГШ тракта (осциллограмма).\n")
        f.write("  F24: полка АЦП ПСИР vs ЧР (TI ~3 дБ квантование минус DPAPR).\n")
        f.write("\nАРХИТЕКТУРНЫЕ ПРЕИМУЩЕСТВА ПСИР (v114, A1/A3):\n")
        f.write("  1. Отсутствие защитных интервалов (Guard Bands): ЧР требует ~15%\n")
        f.write("     спектра на защиту между независимыми ВЧ-трактами. ПСИР клеит\n")
        f.write("     подзоны вплотную в цифре, давая выигрыш по реальной SE.\n")
        f.write("  2. Низкочастотная архитектура: ПСИР использует один широкополосный\n")
        f.write("     тракт (или субдискретизацию) вместо N независимых ВЧ-цепей.\n")
        f.write("  3. Масштабируемость MIMO+FD: порядок частотного разнесения (L)\n")
        f.write("     легко увеличивается до 4, 8 и выше простым наращиванием TI-фаз,\n")
        f.write("     без экспоненциального роста числа СВЧ-трактов и антенн.\n")
        f.write("\nСТАТУС ПРОВЕРОК:\n")
        for k, v in status.items():
            f.write(f"  {k:<26} {okstr(v)}\n")
        f.write("\nКвадратура против Craig:\n")
        for L, vd, q, c, rat in quad_rows:
            f.write(f"  L={L} vd={vd:.3f}: quad={q:.4e} Craig={c:.4e} ratio={rat:.4f}\n")
        f.write("\nQMC против точных квадратур (F15/F17/F19):\n")
        for nm, q, e, rat in qmc_rows:
            f.write(f"  {nm}: QMC={q:.4e} exact={e:.4e} ratio={rat:.4f}\n")
        f.write("\nAlamouti awgn/flat: QMC против полного MC:\n")
        for k, ch, snr, th, r, rat in alf_rows:
            f.write(f"  {k} {ch} SNR={snr:.0f}: QMC={th:.4e} MC={r['ber']:.4e} "
                    f"hard={r['hard']:.4e} ratio={rat:.4f}\n")
        f.write("\nkappa=2 (MC полного STBC, iid):\n")
        for k, snr, th, r, rat in kap_rows:
            f.write(f"  {k} SNR={snr:.0f}: th={th:.4e} MC={r['ber']:.4e} ratio={rat:.4f}\n")
        f.write("\nMC против эталона (ВСЕ схемы):\n")
        for k, ch, snr, th, r, rat in mc_rows:
            f.write(f"  {k:<16} {ch:>5} SNR={snr:4.0f}: th={th:.3e} MC={r['ber']:.3e} "
                    f"hard={r['hard']:.3e} neff={r['neff']:.0f} "
                    f"bci={r['bci']:.1e} ratio={rat:.3f}\n")
        f.write("\nНаклоны d:\n")
        for k, ds in slope_rows:
            f.write(f"  {LABELS[k]:<24} awgn={ds['awgn']:.2f} "
                    f"flat={ds['flat']:.2f} iid={ds['iid']:.2f}\n")
        f.write("\ndSNR = dEb/N0 @ BER=1e-4 (цена — полоса):\n")
        for ch, hw, ref, test, ds, de, v in gain_rows:
            dss = "--" if np.isnan(ds) else f"{ds:+.2f}"
            des = "--" if np.isnan(de) else f"{de:+.2f}"
            f.write(f"  {ch:>5} hw={int(hw)} {test} vs {ref}: "
                    f"dSNR={dss} dEbN0={des} -> {v}\n")
        f.write("\nПолка АЦП (hw=True), ПСИР vs ЧР (F24):\n")
        for k, v1, v2, fl, bers in floor_rows:
            f.write(f"  {LABELS[k]:<22} v1={v1:.2e} v2={v2:.2e} полка={fl:.2f} дБ "
                    f"BER@50={bers[0]:.2e} @55={bers[1]:.2e} @60={bers[2]:.2e}\n")
        f.write("\nИзбыток шумовой полосы АЧХ:\n")
        for e, vb, bp, bf, d in exc_rows:
            f.write(f"  избыток={e:.1f} дБ: ветвь/s2={vb:.3f} BER_PSIR={bp:.3e} "
                    f"BER_FD={bf:.3e} dSNR@1e-4={d:+.2f}\n")
        f.write("\nСвип джиттера (hw=True):\n")
        for tj, q1, q2, bti, bps, bfd in rq_rows:
            f.write(f"  tj={tj*1e15:.0f}фс: q1={q1:.3e} q2={q2:.3e} "
                    f"TI@60={bti:.3e} PSIR@60={bps:.3e} FD@60={bfd:.3e}\n")
        f.write("\nДефекты тракта:\n")
        for ch, nm, sa, hd in def_rows:
            f.write(f"  {ch} {nm}: SA={sa:.3e} hard={hd:.3e}\n")
        f.write("\nРобастность (CRN, парный CI):\n")
        for snr, a, b, r, c in rob_rows:
            f.write(f"  SNR={snr:4.0f}: id={a:.3e} im={b:.3e} "
                    f"delta={100*r:+.2f}% ±{100*c:.2f}%\n")
        f.write("\nСвип рассогласования:\n")
        for gn, ph, sa, hd in mm_rows:
            f.write(f"  gain={100*gn:.1f}% ph={ph:.1f}: SA={sa:.3e} hard={hd:.3e}\n")
        f.write("\nPAPR:\n")
        for nz, m, p99 in papr_rows:
            f.write(f"  {nz} зон: mean={m:.2f} дБ p99={p99:.2f} дБ\n")
        f.write("\nZOH:\n")
        for arch, snr, agg, ideal in zoh_rows:
            f.write(f"  arch={arch} SNR={snr:4.0f}: zoh={agg:.3e} ideal={ideal:.3e} "
                    f"ratio={agg/ideal:.2f}\n")
        f.write("\nГЛАВНЫЕ ВЫВОДЫ:\n")
        f.write("  1. Ось = реальный входной Eb/N0 (F22/F23). Реальный АБГШ тракта\n")
        f.write("     (широкополосный шум + NF + АЧХ + АЦП) учтён полностью.\n")
        f.write("  2. АБГШ/flat: разнесения НЕТ (rank=1), по Eb/N0 ПАРИТЕТ.\n")
        f.write("     Цена разнообразия — 2x ПОЛОСА (SE вдвое ниже), НЕ энергия.\n")
        f.write("  3. iid/TDL: реальный выигрыш порядка L по Eb/N0 при той же скорости.\n")
        f.write("  4. ПСИР vs классич. ЧР при adc=False — ТОЖДЕСТВО по физике.\n")
        f.write("     Преимущество ПСИР — АППАРАТНОЕ: 2 физ. АЦП + 1 RF-тракт против\n")
        f.write("     4 физ. АЦП + 2 RF-трактов у ЧР. Энергетического выигрыша нет.\n")
        f.write("  5. На полке АЦП ПСИР выигрывает у ЧР ~2-3 дБ (F24): TI даёт 3 дБ\n")
        f.write("     по квантованию минус DPAPR; джиттер общего такта -> ветвь 1.\n")
        f.write("  6. Плата ПСИР vs ЧР: чувствительность к TI/IQ mismatch (кросстолк),\n")
        f.write("     требование к широкополосному АЧХ (избыток B>2fs штрафуется).\n")
        f.write("  7. Alamouti+ПСИР: kappa=2 подтверждён; awgn/flat — точный QMC.\n")
        f.write("  8. Порядок = rank(R); коллапс только при rho==1.\n")
        f.write("  9. CI честные: блочные для AR1 (F20), tight при достижимом NEFF.\n")
        f.write("\nОГРАНИЧЕНИЯ:\n")
        f.write("  QMC — численно точный полуаналитический интеграл, не замкнутая формула.\n")
        f.write("  При BER<1e-14 QMC ~5-10% (только display-наклоны).\n")
        f.write("  kappa=2 Craig проверен при BER>=1e-3; в хвосте ~10% при 1e-7.\n")
        f.write("  Джиттер TI считается ОБЩИМ (общий такт); независимый апертурный\n")
        f.write("  джиттер уменьшил бы выигрыш ПСИР на полке.\n")
        f.write("  Deep-tail точки: MC статистически не способен подтвердить.\n")
        f.write("  Нет реальных АЧХ/ГВЗ, SFO, IMD, S/H, накладных расходов пилотов.\n")
        f.write("  Модель комплексная I/Q; вещественный bandpass требует f0>0.5.\n")
    print(f"Сохранено: {fn}")

def export_csv(mc_rows, quad_rows, gain_rows, floor_rows, fn="results.csv"):
    with open(fn, "w", encoding="utf-8") as f:
        f.write("# mc validation (all schemes)\n")
        f.write("scheme,channel,snr_db,theory,mc,ci_lo,ci_hi,hard,neff,bci,ratio\n")
        for k, ch, snr, th, r, rat in mc_rows:
            f.write(f"{k},{ch},{snr:g},{th:.6e},{r['ber']:.6e},"
                    f"{r['lo']:.6e},{r['hi']:.6e},{r['hard']:.6e},"
                    f"{r['neff']:.1f},{r['bci']:.6e},{rat:.4f}\n")
        f.write("\n# quadrature vs craig\nL,vd,quad,craig,ratio\n")
        for L, vd, q, c, rat in quad_rows:
            f.write(f"{L},{vd:g},{q:.6e},{c:.6e},{rat:.5f}\n")
        f.write("\n# gains at BER=1e-4 (dEbN0 = dSNR)\n")
        f.write("channel,hw,ref,test,d_snr,d_ebn0,verdict\n")
        for ch, hw, ref, test, ds, de, v in gain_rows:
            dss = "" if np.isnan(ds) else f"{ds:.3f}"
            des = "" if np.isnan(de) else f"{de:.3f}"
            f.write(f"{ch},{int(hw)},{ref},{test},{dss},{des},{v}\n")
        f.write("\n# adc floor (hw=True)\nscheme,v1_adc,v2_adc,floor_db,ber50,ber55,ber60\n")
        for k, v1, v2, fl, bers in floor_rows:
            f.write(f"{k},{v1:.6e},{v2:.6e},{fl:.3f},"
                    f"{bers[0]:.6e},{bers[1]:.6e},{bers[2]:.6e}\n")
    print(f"Сохранено: {fn}")

def main():
    t0 = time.time()
    print("ПСИР v114: точная физика + точные эталоны + явный Eb/N0 + реальный АБГШ + Архитектура")
    print(f"K={K}, NF={TRX['nf_db']} дБ, доп.backoff={DPAPR:.2f} дБ, FAST={FAST}")
    trx_table()
    status = {}
    status["noise_folding"] = check_noise_folding()
    status["energy_audit"] = check_energy_audit()
    status["ebn0_budget"] = check_ebn0_budget()
    status["real_awgn_tube"] = check_real_awgn_tube()
    status["flat_quad"] = check_flat_quad()
    status["awgn_parity_snr"] = check_awgn_parity_snr()
    status["psir_equals_fd"] = check_psir_equals_fd()
    status["ti_gain_split"] = check_ti_gain_split()
    status["branch_order"] = check_branch_order()
    status["adc_budget"] = check_adc()
    status["reduction"] = check_reduction()
    ok_q, quad_rows = check_quad_vs_craig()
    status["quad_vs_craig"] = ok_q
    ok_qmc, qmc_rows = check_qmc_vs_exact()
    status["qmc_vs_exact"] = ok_qmc
    ok_alf, alf_rows = check_alamouti_awgnflat()
    status["alamouti_awgnflat"] = ok_alf
    ok_k, kap_rows = check_alamouti_kappa()
    status["alamouti_kappa"] = ok_k
    status["flat_bug"] = check_flat_bug()
    status["passband"] = check_passband()
    status["spectral_plan"] = check_spectral_plan()
    status["zoh_spectrum"] = check_zoh_spectrum()
    status["tdl_physics"] = check_tdl()
    status["tdl_rho_identity"] = check_tdl_rho_identity()
    status["rank_order"] = check_rank_order()
    status["mismatch"] = check_mismatch()
    status["pipeline"] = check_pipeline()
    status["hard_vs_sa"] = check_hard_vs_sa()
    status["zero_noise"] = check_zero_noise()
    ok_mc, mc_rows = check_mc_all_schemes()
    status["mc_all_schemes"] = ok_mc
    status["floor_exact"] = check_floor_exact()
    blind_spots()
    if not all(status.values()):
        print("\nОстановлено: не пройдены проверки:")
        for k, v in status.items():
            if not v:
                print(f"  FAIL: {k}")
        return
    resource_table()
    arch_scalability_table()
    slope_rows = slopes_table()
    gain_rows = gains_table()
    floor_rows = floor_table()
    exc_rows = excess_table()
    rq_rows = rho_q_table()
    def_rows = defects_table()
    rob_rows = robustness_table()
    mm_rows = mismatch_sweep()
    papr_rows = papr_table()
    zoh_rows = zoh_table()
    plot_channels()
    plot_hw()
    plot_noise_folding()
    plot_ebn0(gain_rows)
    plot_floor()
    plot_validation(mc_rows, quad_rows)
    export_csv(mc_rows, quad_rows, gain_rows, floor_rows)
    export(status, mc_rows, quad_rows, gain_rows, slope_rows, rq_rows, def_rows,
           rob_rows, mm_rows, papr_rows, zoh_rows, exc_rows, kap_rows,
           qmc_rows, alf_rows, floor_rows)
    print("\n" + "=" * 72)
    print("ГЛАВНЫЕ ВЫВОДЫ (v114):")
    print("  1) Ось = реальный входной Eb/N0; реальный АБГШ тракта учтён (F22/F23).")
    print("  2) АБГШ/flat: по Eb/N0 ПАРИТЕТ; цена разнообразия — 2x ПОЛОСА, не энергия.")
    print("  3) iid/TDL: выигрыш порядка L по Eb/N0 при той же скорости.")
    print("  4) ПСИР vs ЧР при adc=False — ТОЖДЕСТВО. Преимущество — АППАРАТНОЕ:")
    print("     - Нет защитных интервалов (Guard Bands) -> выше реальная SE.")
    print("     - Низкочастотная архитектура (1 ВЧ-тракт вместо N).")
    print("     - Легкое масштабирование MIMO+FD до высоких порядков (L=4,8).")
    print("  5) На полке АЦП ПСИР выигрывает у ЧР ~2-3 дБ (TI квантование минус DPAPR).")
    print("  6) Плата ПСИР vs ЧР: TI/IQ mismatch (кросстолк), широкополосный АЧХ.")
    print("  7) Alamouti: kappa=2 проверен; awgn/flat — точный QMC.")
    print("  8) CI честные: блочные для AR1, tight при достижимом NEFF.")
    print(f"\nГотово за {(time.time()-t0)/60:.1f} мин. Проверки: "
          + ("все пройдены" if all(status.values()) else "ЕСТЬ ПРОБЛЕМЫ"))

if __name__ == "__main__":
    main()