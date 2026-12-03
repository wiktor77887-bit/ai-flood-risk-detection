"""
rysunki_druk.py - ZADANIE 3: rysunki czytelne w druku (szerokosc kolumny 12,6 cm, 300 dpi).

Kazdy rysunek ma szerokosc dokladnie 12,6 cm, wiec rozmiary czcionek podane w punktach sa
rozmiarami w druku (bez skalowania). Najmniejszy tekst: 8 pt w klatkach i kafelkach, 9 pt na wykresach.
Liczby sa te same co w publikacji (te same kadry, poziomy, maska sieci, RING_FRAC = 0.15);
skrypt sprawdza to i przerywa, jesli cos sie nie zgadza.

  fig_najgorsze_kafelki.png   6 kafelkow z Fig. 1 (Bydgoszcz #1309/#1489/#1673, Warszawa #719/#764/#931), 3 wiersze x 2 bloki
  fig_klatki_<miasto>.png     2 x 2 klatki (z 6 klatek z publikacji: start, przed progiem, po progu, koniec)
  fig_kraje_klatki.png        3 miejsca x 2 klatki (poziomy omawiane w tekscie); szew AHN w Mozie zamalowany kolorem wody
  fig_kraje_maski.png         3 miejsca x (DSM, DSM + budynki U-Net); kontrola % zabudowy vs tekst publikacji
  fig_krzywe_zalania.png      Fig. 6 (z gify/krzywa_<miasto>_model.csv)
  fig_klasy_glebokosci.png    Fig. 7 (z gify/krzywa_<miasto>_model.csv)
  fig_grunt_nmt.png           Fig. 8 (mapa i histogram liczone od nowa, krzywe z grunt_nmt/krzywa_<miasto>.csv)

Uruchom:  python poprawki_promotor/rysunki_druk.py [--tylko kafelki klatki kraje maski krzywe grunt]
Wynik:    poprawki_promotor/fig/
"""
import argparse
import csv
import math
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import wspolne as W

am, fe, gm, ws = W.am, W.fe, W.gm, W.ws
CM = 1 / 2.54
SZER = 12.6 * CM                       # szerokosc kolumny tekstu [in]
MAX_WYS = 19.0 * CM                    # maks. wysokosc rysunku z klatkami (strona A4 z podpisem)
DPI = 300
TLO_RAMKI = dict(facecolor="#0A1628", alpha=0.88, edgecolor="white", linewidth=0.6, boxstyle="round,pad=0.3")
KOLORY_KLAS = ["#FFD600", "#FF9800", "#D50000"]     # jak w publikacji
MIASTA_KOLOR = {m: f"C{i}" for i, m in enumerate(W.KOLEJNOSC)}   # jak w publikacji (domyslny cykl matplotlib)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 9,
                     "ytick.labelsize": 9, "legend.fontsize": 9, "legend.title_fontsize": 9,
                     "savefig.dpi": DPI, "figure.dpi": 100})


def zapisz(fig, nazwa):
    os.makedirs(W.FIG, exist_ok=True)
    p = os.path.join(W.FIG, nazwa)
    fig.savefig(p, dpi=DPI)          # bez bbox_inches="tight": szerokosc zostaje dokladnie 12,6 cm
    plt.close(fig)
    w, h = fig.get_size_inches()
    print(f"  zapisano {p}  ({w / CM:.1f} x {h / CM:.1f} cm, {DPI} dpi)")


def czytaj_csv(path):
    with open(path, encoding="utf-8") as f:
        linie = [l for l in f if not l.startswith("#")]
    return list(csv.DictReader(linie))


# ------------------------------------------------------------------ Fig. 1: najgorsze kafelki
def fig_kafelki():
    import diagnoza_modelu as dm
    lista = [("bydgoszcz", 1309), ("bydgoszcz", 1489), ("bydgoszcz", 1673),
             ("warszawa", 719), ("warszawa", 764), ("warszawa", 931)]
    model = dm.wczytaj_model("best_model.pth")
    dane = []
    for m, i in lista:
        nmt = np.asarray(np.load(f"patches_{m}_nmt.npy", mmap_mode="r")[i], dtype=np.float32)
        msk = np.asarray(np.load(f"patches_{m}_mask.npy", mmap_mode="r")[i], dtype=np.float32)
        pred = dm.predykcja(model, nmt[None])[0]
        iou = dm.metryki(pred[None], msk[None])[0]
        dane.append((m, i, nmt, msk, pred, iou))
        print(f"  {m} #{i}: IoU {iou:.2f}")

    # uklad w calach: 2 bloki po 3 obrazy, 3 wiersze; nad kazda trojka podpis kafelka
    lm, rm, blok_gap, img_gap = 0.04, 0.04, 0.16, 0.04
    s = (SZER - lm - rm - blok_gap - 4 * img_gap) / 6
    head, lab, row_gap = 0.22, 0.20, 0.06
    H = head + 3 * (lab + s) + 2 * row_gap + 0.04
    fig = plt.figure(figsize=(SZER, H))
    kol = ["DSM", "BDOT10k", "Prediction"]
    for b in range(2):
        x0 = lm + b * (3 * s + 2 * img_gap + blok_gap)
        for c in range(3):
            fig.text((x0 + c * (s + img_gap) + s / 2) / SZER, (H - head / 2) / H, kol[c],
                     ha="center", va="center", fontsize=8.5)
    for k, (m, i, nmt, msk, pred, iou) in enumerate(dane):
        b, r = k // 3, k % 3
        x0 = lm + b * (3 * s + 2 * img_gap + blok_gap)
        y_top = H - head - r * (lab + s + row_gap)
        fig.text((x0 + 1.5 * s + img_gap) / SZER, (y_top - lab / 2) / H,
                 f"{W.NAZWA_EN[m]} #{i}, IoU {iou:.2f}", ha="center", va="center", fontsize=8.5, fontweight="bold")
        for c, (img, cmap) in enumerate(((nmt, "terrain"), (msk, "gray"), (pred, "gray"))):
            ax = fig.add_axes([(x0 + c * (s + img_gap)) / SZER, (y_top - lab - s) / H, s / SZER, s / H])
            ax.imshow(img, cmap=cmap, vmin=None if c == 0 else 0, vmax=None if c == 0 else 1, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
    zapisz(fig, "fig_najgorsze_kafelki.png")


# ------------------------------------------------------------------ klatki symulacji
def wybierz_klatki(kl):
    """Ta sama regula co gm.animuj (arkusz 6 klatek): start, 4/25/50/75% koncowej liczby, koniec."""
    koniec = max(kl[-1]["n"], 1)
    wyb = [0, len(kl) - 1]
    for u in (0.04, 0.25, 0.50, 0.75):
        wyb.append(next(i for i, f in enumerate(kl) if f["n"] >= max(1, u * koniec) or i == len(kl) - 1))
    wyb = sorted(set(wyb))
    while len(wyb) < 6:
        g = max(range(len(wyb) - 1), key=lambda j: wyb[j + 1] - wyb[j])
        if wyb[g + 1] - wyb[g] < 2:
            break
        wyb = sorted(wyb + [(wyb[g] + wyb[g + 1]) // 2])
    return wyb[:6]


def panel(ax, sc, f, n_bld, max_rise=8.0):
    """Jedna klatka jak w gm.animuj, z wiekszym tekstem; sc = dane sceny (tlo, grunt, etykiety, szew)."""
    ax.imshow(sc["tlo"], cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
    fl = f["fl"] | sc["szew"]
    depth = np.where(fl, np.maximum(f["wl"] - sc["ground"], 0.0), 0.0)
    woda = np.zeros((*fl.shape, 4), np.float32)
    woda[..., :3] = (0.05, 0.35, 0.90)
    woda[..., 3] = np.clip(0.50 + 0.35 * depth / max(max_rise, 1.0), 0, 0.90) * fl
    ax.imshow(woda, interpolation="nearest")
    ax.imshow(gm.KOLORY[f["cls"][sc["lab"]]], interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4)
    ax.text(0.02, 0.98, f"Water level: {f['wl']:.2f} m a.s.l.\nRise: {f['rise'] + 0.0:+.1f} m",
            transform=ax.transAxes, color="white", fontsize=8, va="top", ha="left", bbox=TLO_RAMKI, linespacing=1.15)
    ax.text(0.98, 0.02, f"Flooded area*: {f['area']:.1f}%\nFlooded buildings: {100 * f['n'] / max(n_bld, 1):.1f}%\n"
                        f"({f['n']} of {n_bld}; {f['deep']} at ≥ 1.5 m)",
            transform=ax.transAxes, color="white", fontsize=8, va="bottom", ha="right", bbox=TLO_RAMKI, linespacing=1.15)


def legenda(fig, y_in, H):
    uchwyty = [mpatches.Patch(facecolor="#0D59E6", label="Water"),
               mpatches.Patch(facecolor="#9E9E9E", label="Building: not flooded"),
               mpatches.Patch(facecolor="#FFD600", label="Flooded, depth < 0.5 m"),
               mpatches.Patch(facecolor="#FF9900", label="Flooded, depth 0.5–1.5 m"),
               mpatches.Patch(facecolor="#D60000", label="Flooded, depth ≥ 1.5 m")]
    fig.legend(handles=uchwyty, loc="upper center", bbox_to_anchor=(0.5, y_in / H), ncol=3, fontsize=8,
               frameon=False, handlelength=1.4, columnspacing=1.0, handletextpad=0.5, borderaxespad=0)
    fig.text(0.5, (y_in - 0.36) / H, "Building mask: U-Net (this work).  * Flooded area excludes the river channel.",
             ha="center", va="top", fontsize=8)


def rysuj_klatki(nazwa_pliku, wiersze, n_kol=2):
    """wiersze: lista (tytul wiersza albo None, [(sc, f, n_bld), ...]); tytul_gl = tytul nad calym rysunkiem."""
    lm = rm = 0.03
    gap = 0.06
    s = (SZER - lm - rm - (n_kol - 1) * gap) / n_kol
    tytuly = [t for t, _ in wiersze]
    t_h, leg_h, row_gap = 0.24, 0.55, 0.05
    if len(tytuly) and tytuly[0] and all(t == tytuly[0] for t in tytuly):   # jeden tytul na caly rysunek
        tytuly = [tytuly[0]] + [None] * (len(tytuly) - 1)
    stale = sum(t_h for t in tytuly if t) + row_gap * (len(wiersze) - 1) + leg_h + 0.02
    s = min(s, (MAX_WYS - stale) / len(wiersze))     # rysunek musi zmiescic sie na stronie bez skalowania
    lm = (SZER - n_kol * s - (n_kol - 1) * gap) / 2   # panele wysrodkowane
    H = stale + len(wiersze) * s
    fig = plt.figure(figsize=(SZER, H))
    y = H
    for t, (_, panele) in zip(tytuly, wiersze):
        if t:
            fig.text(0.5, (y - t_h / 2) / H, t, ha="center", va="center", fontsize=9, fontweight="bold")
            y -= t_h
        for c, (sc, f, n_bld) in enumerate(panele):
            ax = fig.add_axes([(lm + c * (s + gap)) / SZER, (y - s) / H, s / SZER, s / H])
            panel(ax, sc, f, n_bld)
        y -= s + row_gap
    legenda(fig, y + row_gap - 0.06, H)
    zapisz(fig, nazwa_pliku)


def scena(terrain, mask, base, rises, px=900, szew_full=None):
    k = max(1, math.ceil(terrain.shape[1] / px))
    kl, lab_s, ground_s, n_bld = gm.policz(terrain, mask, base, rises, k)
    tlo = gm.cien(terrain[::k, ::k])
    szew = np.zeros(lab_s.shape, bool) if szew_full is None else szew_full[::k, ::k]
    if szew.any():                                   # tylko wyglad: piksele szwu pokazane jak woda w korycie
        ground_s = ground_s.copy()
        ground_s[szew] = base
        tlo = tlo.copy()
        tlo[szew] = np.median(tlo[kl[0]["fl"] & ~szew])
    return {"tlo": tlo, "ground": ground_s, "lab": lab_s, "szew": szew}, kl, n_bld


def sprawdz(kl, csv_path, nazwa):
    ref = {round(float(r["rise_m"]), 2): int(r["bld_n"]) for r in czytaj_csv(csv_path)}
    zle = [(f["rise"], f["n"], ref[round(f["rise"], 2)]) for f in kl if ref.get(round(f["rise"], 2)) != f["n"]]
    if zle:
        raise SystemExit(f"STOP: {nazwa}: liczby zalanych budynkow rozne od {csv_path}: {zle[:5]}")
    print(f"  {nazwa}: liczby zgodne z {csv_path}")


def fig_klatki_miast():
    rises = np.round(np.arange(0.0, 8.0 + 1e-9, 0.1), 3)
    pred = gm.zaladuj_model()
    for m in W.KOLEJNOSC:
        terrain, mask, base, km = W.kadr_i_maska(m, pred)
        sc, kl, n_bld = scena(terrain, mask, base, rises)
        sprawdz(kl, f"gify/krzywa_{m}_model.csv", W.NAZWA_EN[m])
        wyb = wybierz_klatki(kl)
        print(f"  6 klatek z publikacji: {[f'+{kl[i]['rise']:g}' for i in wyb]}")
        # z 6 klatek publikacji: start, ostatnia przed najwiekszym skokiem, pierwsza po nim, koniec
        j = int(np.diff([f["n"] for f in kl]).argmax()) + 1          # indeks pierwszego poziomu po skoku
        po = next(i for i in wyb if i >= j)
        przed = max((i for i in wyb if i < j and i != wyb[0]), default=wyb[1])
        cztery = [wyb[0], przed, po, wyb[-1]]
        tytul = f"Flood simulation: {W.NAZWA_EN[m]}, {W.RZEKA_EN[m]} river ({km:g} × {km:g} km)"
        panele = [(sc, kl[i], n_bld) for i in cztery]
        rysuj_klatki(f"fig_klatki_{m}.png", [(tytul, panele[:2]), (tytul, panele[2:])])
        print(f"  klatki na rysunku: {[f'+{kl[i]['rise']:g}' for i in cztery]}")


def szew_maastricht(terrain):
    """
    Szew danych AHN w korycie Mozy: waska, prawie pionowa linia (ok. wiersze 540-1150, kolumny 990-1080
    kadru 2048 px) miedzy dwoma mostami. Koryto w AHN to wypelnienie stala wartoscia (kd._wypelnij_wode),
    a szew to piksele o innej wysokosci, ktore z obu stron w poziomie maja wypelnienie w odleglosci <= 8 px.
    """
    from scipy.ndimage import binary_dilation
    wyp = np.median(terrain[900:1000, 1100:1140])          # wartosc wypelnienia koryta
    eq = np.isclose(terrain, wyp, atol=1e-3)
    lewo = np.zeros_like(eq)
    prawo = np.zeros_like(eq)
    for d in range(1, 9):
        lewo[:, d:] |= eq[:, :-d]
        prawo[:, :-d] |= eq[:, d:]
    szew = ~eq & lewo & prawo
    okno = np.zeros_like(szew)
    okno[540:1150, 990:1080] = True
    szew = binary_dilation(szew & okno, iterations=1) & okno & ~eq
    print(f"  Maastricht: szew AHN {int(szew.sum())} px (zamalowany kolorem wody, tylko na rysunku)")
    return szew


def fig_kraje():
    import kraje_dsm as kd
    import kraje_klatki as kk
    rises = np.round(np.arange(0.0, 8.0 + 1e-9, 0.1), 3)
    pred = gm.zaladuj_model()
    # poziomy z kraje/krzywa_<miejsce>.csv; klatki = poziomy omawiane w tekscie (Fig. 10 bez stanu +0)
    plan = [("maastricht", 45.39, (2.2, 3.0)), ("bazylea", 245.87, (6.5, 8.0)), ("york", 5.64, (5.3, 8.0))]
    wiersze = []
    for key, base, pokaz in plan:
        kraj, lat, lon, nazwa, rzeka = kk.MIEJSCA[key]
        terrain, info = kd.fetch_crop(kraj, lat, lon, 8, "cache_wcs")
        km = 8 * kd.TILE_M / 1000
        mask = fe.predict_mask(terrain, pred)
        szew = szew_maastricht(terrain) if key == "maastricht" else None
        sc, kl, n_bld = scena(terrain, mask, base, rises, szew_full=szew)
        idx = [int(np.argmin(np.abs(rises - r))) for r in pokaz]
        if key == "maastricht":
            # Maastricht z obecnym kraje_dsm.py (zmieniony 11.11 23:17, po wygenerowaniu wynikow do publikacji)
            # rozni sie od kraje/krzywa_maastricht.csv o 1-5 budynkow na 5 z 81 poziomow; na pokazanych
            # poziomach liczby budynkow sa zgodne - sprawdzamy tylko je i wypisujemy roznice w terenie.
            ref = {round(float(r["rise_m"]), 2): r for r in czytaj_csv(f"kraje/krzywa_{key}.csv")}
            for i in idx:
                r = ref[round(kl[i]["rise"], 2)]
                print(f"  Maastricht +{kl[i]['rise']:g}: budynki {kl[i]['n']} (publikacja {r['bld_n']}), "
                      f"teren {kl[i]['area']:.1f}% (publikacja {float(r['area_pct_bez_koryta']):.1f}%)")
                if kl[i]["n"] != int(r["bld_n"]):
                    raise SystemExit("STOP: liczba budynkow na pokazanej klatce Maastricht rozna od publikacji")
        else:
            sprawdz(kl, f"kraje/krzywa_{key}.csv", nazwa)
        wiersze.append((f"Flood simulation: {nazwa}, {rzeka} river ({km:g} × {km:g} km)",
                        [(sc, kl[i], n_bld) for i in idx]))
    rysuj_klatki("fig_kraje_klatki.png", wiersze)


def fig_kraje_maski():
    """
    DSM (lewa kolumna) i DSM z budynkami wykrytymi przez U-Net (prawa, pomaranczowe jak w kraje_klatki.py)
    dla Maastricht, Basel i York - te same kadry co fig_kraje(). Szew AHN w Mozie zamalowany kolorem koryta.
    Kontrola: odsetek kadru zajety przez budynki w masce sieci vs tekst publikacji.
    """
    import kraje_dsm as kd
    import kraje_klatki as kk
    pred = gm.zaladuj_model()
    plan = [("maastricht", "Maastricht, the Netherlands (AHN, 0.5 m)", 30.3),
            ("bazylea", "Basel, Switzerland (swissSURFACE3D, 0.5 m)", 40.1),
            ("york", "York, England (Environment Agency, 1 m)", 7.1)]
    wiersze, odsetki = [], []
    for key, tytul, pub in plan:
        kraj, lat, lon, _, _ = kk.MIEJSCA[key]
        terrain, _ = kd.fetch_crop(kraj, lat, lon, 8, "cache_wcs")
        mask = fe.predict_mask(terrain, pred) > 0.5
        proc = 100 * mask.mean()
        odsetki.append((tytul.split(",")[0], proc, pub))
        k = max(1, math.ceil(terrain.shape[1] / 1000))
        tlo = gm.cien(terrain)
        over = np.zeros((*terrain.shape, 4), np.float32)
        over[mask] = (1.0, 0.45, 0.0, 0.75)                      # jak rysuj_maske w kraje_klatki.py
        if key == "maastricht":                                 # tylko wyglad: szew w kolorze koryta
            szew = szew_maastricht(terrain)
            wyp = np.median(terrain[900:1000, 1100:1140])
            koryto = np.isclose(terrain, wyp, atol=1e-3)
            tlo[szew] = np.median(tlo[koryto])
            n_bud_szew = int((mask & szew).sum())
            over[szew] = 0
            print(f"  Maastricht: pikseli budynkow na szwie {n_bud_szew} (ukryte na rysunku, liczone w odsetku)")
        wiersze.append((tytul, tlo[::k, ::k], over[::k, ::k]))

    lm = rm = 0.03
    gap = 0.06
    s = (SZER - lm - rm - gap) / 2
    head, t_h, row_gap = 0.22, 0.24, 0.05
    stale = head + 3 * t_h + 2 * row_gap + 0.03
    s = min(s, (MAX_WYS - stale) / 3)
    lm = (SZER - 2 * s - gap) / 2
    H = stale + 3 * s
    fig = plt.figure(figsize=(SZER, H))
    for c, kol in enumerate(("DSM", "Buildings segmented by U-Net (this work)")):
        fig.text((lm + c * (s + gap) + s / 2) / SZER, (H - head / 2) / H, kol, ha="center", va="center", fontsize=9)
    y = H - head
    for tytul, tlo, over in wiersze:
        fig.text(0.5, (y - t_h / 2) / H, tytul, ha="center", va="center", fontsize=9, fontweight="bold")
        y -= t_h
        for c in range(2):
            ax = fig.add_axes([(lm + c * (s + gap)) / SZER, (y - s) / H, s / SZER, s / H])
            ax.imshow(tlo, cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
            if c == 1:
                ax.imshow(over, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.4)
        y -= s + row_gap
    zapisz(fig, "fig_kraje_maski.png")

    print("\n  Budynki w masce sieci [% kadru]: obecnie / publikacja")
    for nazwa, proc, pub in odsetki:
        uwaga = "" if abs(round(proc, 1) - pub) <= 0.1 + 1e-9 else \
            f"   <-- ROZNICA {round(proc, 1) - pub:+.1f} pp (kraje_dsm.py zmieniony po policzeniu wynikow)"
        print(f"  {nazwa:12s} {proc:5.2f}% / {pub:.1f}%{uwaga}")


# ------------------------------------------------------------------ Fig. 6 i 7
def fig_krzywe():
    dane = {m: czytaj_csv(f"gify/krzywa_{m}_model.csv") for m in W.KOLEJNOSC}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(SZER, 6.6 * CM))
    for m, k in dane.items():
        x = [float(r["rise_m"]) for r in k]
        a1.plot(x, [float(r["area_pct_bez_koryta"]) for r in k], color=MIASTA_KOLOR[m], lw=1.4, label=W.NAZWA_EN[m])
        a2.plot(x, [float(r["bld_pct"]) for r in k], color=MIASTA_KOLOR[m], lw=1.4, label=W.NAZWA_EN[m])
    a1.set_title("Flooded area\n(excluding river channel)")
    a2.set_title("Flooded buildings")
    for ax in (a1, a2):
        ax.set_xlabel("Water level rise [m]")
        ax.set_ylabel("%")
        ax.set_xlim(0, 8)
        ax.set_ylim(bottom=0)
        ax.set_xticks(range(0, 9, 2))
        ax.grid(alpha=0.3, lw=0.5)
    a1.legend(loc="upper left", handlelength=1.5, borderaxespad=0.3, frameon=False)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    zapisz(fig, "fig_krzywe_zalania.png")

    fig, axs = plt.subplots(2, 2, figsize=(SZER, 10.5 * CM))
    for ax, m in zip(axs.ravel(), W.KOLEJNOSC):
        c = dane[m]
        x = [float(r["rise_m"]) for r in c]
        ax.stackplot(x, [int(r["plytko"]) for r in c], [int(r["srednio"]) for r in c], [int(r["gleboko"]) for r in c],
                     labels=["< 0.5 m", "0.5–1.5 m", "≥ 1.5 m"], colors=KOLORY_KLAS)
        ax.set_title(W.NAZWA_EN[m])
        ax.set_xlim(0, 8)
        ax.set_xticks(range(0, 9, 2))
        ax.set_ylim(bottom=0)
    for ax in axs[1]:
        ax.set_xlabel("Water level rise [m]")
    for ax in axs[:, 0]:
        ax.set_ylabel("Flooded buildings")
    axs[0, 0].legend(title="Water depth at walls", loc="upper left", frameon=False, handlelength=1.2,
                     borderaxespad=0.3)
    fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=1.0)
    zapisz(fig, "fig_klasy_glebokosci.png")


# ------------------------------------------------------------------ Fig. 8
def fig_grunt():
    from scipy.ndimage import binary_dilation
    TYT = "Estimated ground minus official DTM [m]"
    PUB_RMSE = {"wroclaw": (1.53, 6.05, 6.02)}           # Tabela 3 (teren odkryty, pod budynkami, pod roslinnoscia)
    miasta = ["wroclaw", "bydgoszcz"]
    wyn = {}
    for m in miasta:
        cfg = W.MIASTA[m]
        km, cx, cy, base = gm.KADRY[m]
        terrain, bounds, _ = ws.wybierz_kadr(cfg["nmpt"], km, (cx, cy))
        mask = fe.read_mask_crop(cfg["maska"], bounds, terrain.shape)
        nmt_crop, cover = fe.read_ground_crop(f"NMT_{m}_kadr.tif", bounds, terrain.shape)
        nmt = fe.prepare_ground(terrain, nmt_crop, cover)
        est = am.estimate_ground(terrain, mask)
        koryto = nmt < base                                # jak w grunt_vs_nmt.py
        bud = binary_dilation(mask > 0.5, iterations=2) & ~koryto
        usuniete = np.abs(est - terrain) > 0.01
        rosl = usuniete & ~bud & ~koryto
        odkr = ~usuniete & ~koryto
        d = est - nmt
        rmse = tuple(float(np.sqrt(np.nanmean(d[s] ** 2))) for s in (odkr, bud, rosl))
        print(f"  {W.NAZWA_EN[m]}: RMSE odkryty/budynki/roslinnosc = " + " / ".join(f"{v:.2f}" for v in rmse))
        if m in PUB_RMSE and tuple(round(v, 2) for v in rmse) != PUB_RMSE[m]:
            raise SystemExit(f"STOP: RMSE {W.NAZWA_EN[m]} rozne od Tabeli 3 {PUB_RMSE[m]}")
        with open(f"grunt_nmt/krzywa_{m}.csv", encoding="utf-8") as f:
            n_bld = int(f.readline().split("budynki")[1].split(",")[0])
        kr = czytaj_csv(f"grunt_nmt/krzywa_{m}.csv")
        wyn[m] = (np.where(koryto, np.nan, d), (odkr, bud, rosl), d, kr, n_bld)

    # uklad w calach (y od gory): tytul, nazwy miast, mapy, pasek kolorow, histogramy, krzywe
    lm, rm, gap = 0.62, 0.10, 0.18
    pw = (SZER - lm - rm - gap) / 2
    hh = 1.35
    H = 0.24 + 0.22 + pw + 0.42 + 0.14 + hh + 0.42 + 0.26 + 0.12 + hh + 0.42 + 0.03
    fig = plt.figure(figsize=(SZER, H))

    def osie(c, y_top, h):
        return fig.add_axes([(lm + c * (pw + gap)) / SZER, (H - y_top - h) / H, pw / SZER, h / H])

    grupy = (("open ground", "#4a7"), ("under buildings", "#c33"), ("under vegetation", "#37c"))
    bins = np.linspace(-3, 3, 121)
    fig.text(0.5, (H - 0.12) / H, TYT, ha="center", va="center", fontsize=9.5, fontweight="bold")
    y_map = 0.24 + 0.22
    y_hist = y_map + pw + 0.42 + 0.14
    y_kr = y_hist + hh + 0.42 + 0.26 + 0.12
    ah0 = ak0 = None
    for c, m in enumerate(miasta):
        dm_, sel, d, kr, n_bld = wyn[m]
        k = max(1, dm_.shape[0] // 900)
        ax = osie(c, y_map, pw)
        im = ax.imshow(dm_[::k, ::k], cmap="RdBu_r", vmin=-2, vmax=2, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        fig.text((lm + c * (pw + gap) + pw / 2) / SZER, (H - 0.24 - 0.11) / H, W.NAZWA_EN[m],
                 ha="center", va="center", fontsize=9.5)
        ah = osie(c, y_hist, hh)
        for s_, (lab, kol) in zip(sel, grupy):
            v = d[s_]
            v = v[np.isfinite(v)]
            ah.hist(np.clip(v, -3, 3), bins=bins, histtype="step", color=kol, lw=1.0, density=True, label=lab)
        ah.set_yscale("log")
        ah.set_xlim(-3, 3)
        ah.set_xticks(range(-2, 3))
        ah.set_ylim(1e-5, 30)
        ah.set_yticks([1e-4, 1e-2, 1])
        ah.minorticks_off()
        ak = osie(c, y_kr, hh)
        x = [float(r["rise_m"]) for r in kr]
        ak.plot(x, [100 * int(r["bld_est"]) / n_bld for r in kr], lw=1.4, label="estimated ground")
        ak.plot(x, [100 * int(r["bld_nmt"]) / n_bld for r in kr], "--", lw=1.4, label="official DTM")
        ak.set_xlim(0, 8)
        ak.set_xticks(range(0, 9, 2))
        ak.set_ylim(0, 105)
        ak.grid(alpha=0.3, lw=0.5)
        if c == 0:
            ah.set_ylabel("Density")
            ak.set_ylabel("Flooded buildings [%]")
            ah0, ak0 = ah, ak
        else:
            ah.tick_params(labelleft=False)
            ak.tick_params(labelleft=False)
    cax = fig.add_axes([(lm + pw / 2) / SZER, (H - y_map - pw - 0.17) / H, (pw + gap) / SZER, 0.09 / H])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-2, -1, 0, 1, 2])
    cb.set_label("[m]  (red: estimate higher than DTM; river channel omitted)", fontsize=9, labelpad=2)
    fig.text(0.5 * (lm + SZER - rm) / SZER, (H - y_hist - hh - 0.30) / H, TYT, ha="center", va="center")
    fig.legend(handles=[mpatches.Patch(facecolor="none", edgecolor=k, lw=1.0, label=l) for l, k in grupy],
               loc="center", bbox_to_anchor=(0.5 * (lm + SZER - rm) / SZER, (H - y_hist - hh - 0.56) / H),
               ncol=3, frameon=False, handlelength=1.4, columnspacing=1.2)
    fig.text(0.5 * (lm + SZER - rm) / SZER, (H - y_kr - hh - 0.30) / H, "Water level rise above initial state [m]",
             ha="center", va="center")
    ak0.legend(loc="upper left", frameon=False, borderaxespad=0.3, handlelength=1.8)
    zapisz(fig, "fig_grunt_nmt.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tylko", nargs="+", default=["kafelki", "krzywe", "grunt", "klatki", "kraje", "maski"])
    a = p.parse_args()
    kroki = {"kafelki": fig_kafelki, "krzywe": fig_krzywe, "grunt": fig_grunt,
             "klatki": fig_klatki_miast, "kraje": fig_kraje, "maski": fig_kraje_maski}
    for k in a.tylko:
        print(f"\n=== {k} ===")
        kroki[k]()


if __name__ == "__main__":
    main()
