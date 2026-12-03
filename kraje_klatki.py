"""
kraje_klatki.py - symulacja zalania dla przykladowych miejsc w Holandii, Szwajcarii i Anglii (sekcja 4.6).

Dla kazdego miejsca:
  1. pobiera NMPT (DSM) z geoportalu danego kraju (kraje_dsm.py, jak strona "Wybierz miejsce"),
  2. wykrywa budynki siecia (best_model.pth) - maski urzedowej tu nie ma, wiec segmentacje oceniamy wzrokowo,
  3. wyznacza poziom wody w stanie poczatkowym z plaskich powierzchni w NMPT (jak gify_miasta.py),
  4. liczy zalanie co 10 cm do +8 m, zapisuje GIF, arkusz 6 klatek, obraz maski budynkow i podsumowanie.

UZYCIE (w folderze z kraje_dsm.py, gify_miasta.py, wyniki_symulacji.py, best_model.pth):
  python kraje_klatki.py                                   <- Maastricht, Bazylea, York
  python kraje_klatki.py --miejsca arnhem berno londyn
  python kraje_klatki.py --miejsca york --poziom york 10.5  <- reczny poziom wody [m n.p.m.]
  python kraje_klatki.py --punkt NL 52.3730 4.8990 Amsterdam Amstel

Dostepne miejsca: maastricht, arnhem, bazylea, berno, york, londyn, newcastle
Wyniki: folder kraje/ (podsumowanie.txt, flood_<miejsce>.gif, flood_<miejsce>_klatki.png,
        fig_maska_<miejsce>.png, krzywa_<miejsce>.csv)
"""
import argparse
import math
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import gify_miasta as gm
import kraje_dsm as kd

am, fe = gm.am, gm.fe

# klucz: (kraj, lat, lon, nazwa na rysunkach, rzeka na rysunkach)
MIEJSCA = {
    "maastricht": ("NL", 50.8495, 5.6960, "Maastricht", "Meuse"),
    "arnhem":     ("NL", 51.9810, 5.9070, "Arnhem", "Rhine"),
    "bazylea":    ("CH", 47.5590, 7.5880, "Basel", "Rhine"),
    "berno":      ("CH", 46.9480, 7.4474, "Bern", "Aare"),
    "york":       ("GB", 53.9590, -1.0800, "York", "Ouse"),
    "londyn":     ("GB", 51.5074, -0.1278, "London", "Thames"),
    "newcastle":  ("GB", 54.9690, -1.6040, "Newcastle", "Tyne"),
}
KRAJ_EN = {"NL": "Netherlands", "CH": "Switzerland", "GB": "England"}


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--miejsca", nargs="+", default=["maastricht", "bazylea", "york"], choices=list(MIEJSCA))
    p.add_argument("--punkt", nargs=5, action="append", metavar=("KRAJ", "LAT", "LON", "NAZWA", "RZEKA"),
                   help="wlasne miejsce, np. --punkt NL 52.3730 4.8990 Amsterdam Amstel")
    p.add_argument("--poziom", nargs=2, action="append", metavar=("MIEJSCE", "M_NPM"))
    p.add_argument("--km", type=float, default=1.0, help="bok kadru [km] (domyslnie 1)")
    p.add_argument("--max-rise", type=float, default=8.0)
    p.add_argument("--step", type=float, default=0.1)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--fps", type=int, default=6)
    p.add_argument("--px", type=int, default=900)
    p.add_argument("--zwolnij", type=float, default=3.0)
    p.add_argument("--out", default="kraje")
    return p.parse_args()


def rysuj_maske(terrain, mask, nazwa, kraj, path, k):
    """NMPT i ten sam NMPT z wykrytymi budynkami - do wzrokowej oceny segmentacji."""
    t = gm.cien(terrain[::k, ::k])
    fig, ax = plt.subplots(1, 2, figsize=(12, 6.2))
    ax[0].imshow(t, cmap="gray", vmin=0, vmax=1)
    ax[0].set_title(f"{nazwa} ({KRAJ_EN[kraj]}): DSM")
    ax[1].imshow(t, cmap="gray", vmin=0, vmax=1)
    over = np.zeros((*t.shape, 4), np.float32)
    over[mask[::k, ::k] > 0.5] = (1.0, 0.45, 0.0, 0.75)
    ax[1].imshow(over, interpolation="nearest")
    ax[1].set_title("Buildings detected by U-Net (this work)")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    a = parse()
    os.makedirs(a.out, exist_ok=True)
    poziomy = {m: float(v) for m, v in (a.poziom or [])}
    lista = {m: MIEJSCA[m] for m in a.miejsca}
    for kraj, lat, lon, nazwa, rzeka in (a.punkt or []):
        lista[nazwa.lower()] = (kraj.upper(), float(lat), float(lon), nazwa, rzeka)
    rises = np.round(np.arange(0.0, a.max_rise + 1e-9, a.step), 3)
    n_tiles = max(1, math.ceil(a.km * 1000 / kd.TILE_M))
    km = n_tiles * kd.TILE_M / 1000
    pred = gm.zaladuj_model()
    raport = []

    def r_(s=""):
        print(s)
        raport.append(s)

    for key, (kraj, lat, lon, nazwa, rzeka) in lista.items():
        r_(f"\n##### {nazwa} ({kd.KRAJE[kraj]['nazwa']}): {lat:.4f}, {lon:.4f}, kadr {km:.2f} km #####")
        r_(f"  Zrodlo: {kd.KRAJE[kraj]['zrodlo']}")
        t0 = time.time()
        try:
            terrain, info = kd.fetch_crop(kraj, lat, lon, n_tiles, "cache_wcs", workers=a.workers,
                                          progress=lambda i, n: print(f"    kafelek {i}/{n} ({time.time() - t0:.0f} s)", end="\r"))
        except Exception as e:
            print()
            r_(f"  POMIJAM: nie udalo sie pobrac danych ({e})")
            continue
        print()
        t_pob = time.time() - t0
        r_(f"  Pobieranie: {info['tiles']} kafelkow w {t_pob:.0f} s (z cache {info['from_cache']}), "
           f"braki danych {100 * info['nan_frac']:.1f}%, teren {np.percentile(terrain, 1):.1f}-{np.percentile(terrain, 99):.1f} m")
        t1 = time.time()
        mask = fe.predict_mask(terrain, pred)
        r_(f"  Segmentacja: {time.time() - t1:.0f} s, budynki {100 * (mask > 0.5).mean():.1f}% kadru")

        pw = gm.poziomy_wody(terrain)
        r_("  Plaskie powierzchnie [m / % kadru]: " + ", ".join(f"{z:.2f} / {p:.1f}" for z, p in pw))
        if key in poziomy:
            base, skad = poziomy[key], "recznie"
        elif pw:
            base, inne = gm.wybierz_poziom(pw)
            skad = "z plaskich powierzchni" + (f" (UWAGA: inna woda na {', '.join(f'{z:.1f}' for z in inne)} m)" if inne else "")
        else:
            base = am.estimate_river_surface(am.estimate_ground(terrain, mask)) + am.RIVER_MARGIN_M
            skad = "z histogramu (brak plaskich powierzchni)"
        r_(f"  Poziom wody w stanie poczatkowym: {base:.2f} m ({skad})")

        k = max(1, math.ceil(terrain.shape[1] / a.px))
        t2 = time.time()
        kl, lab_s, ground_s, n_bld = gm.policz(terrain, mask, base, rises, k)
        r_(f"  Symulacja: {time.time() - t2:.0f} s, budynki (>= {am.MIN_BLD_PX} px): {n_bld}")
        r_(f"  {'wzrost[m]':>9s} {'teren%':>7s} {'budynki':>8s} {'%':>6s} {'>=1,5 m':>8s}")
        for x in range(0, int(a.max_rise) + 1):
            i = int(np.argmin(np.abs(rises - x)))
            r_(f"  {rises[i]:9.1f} {kl[i]['area']:7.1f} {kl[i]['n']:8d} {100 * kl[i]['n'] / max(n_bld, 1):6.1f} {kl[i]['deep']:8d}")
        dn = np.diff([f["n"] for f in kl])
        j = int(dn.argmax())
        r_(f"  Najwiekszy przyrost: {kl[j]['n']} -> {kl[j + 1]['n']} budynkow miedzy +{rises[j]:.1f} a +{rises[j + 1]:.1f} m")

        with open(os.path.join(a.out, f"krzywa_{key}.csv"), "w", encoding="utf-8") as f:
            f.write(f"# {nazwa} ({kraj}): {lat:.5f} {lon:.5f}, kadr {km:.2f} km, poziom {base:.2f} m, budynki {n_bld}, maska U-Net\n")
            f.write("rise_m,area_pct_bez_koryta,bld_n,bld_pct,plytko,srednio,gleboko\n")
            for fr in kl:
                c = [int((fr["fb"] & (fr["cls"] == q)).sum()) for q in (1, 2, 3)]
                f.write(f"{fr['rise']:.2f},{fr['area']:.3f},{fr['n']},{100 * fr['n'] / max(n_bld, 1):.3f},{c[0]},{c[1]},{c[2]}\n")
        rysuj_maske(terrain, mask, nazwa, kraj, os.path.join(a.out, f"fig_maska_{key}.png"), max(1, terrain.shape[1] // 1000))
        gm.RZEKA[key] = rzeka
        t3 = time.time()
        gm.animuj(key, nazwa, terrain, kl, lab_s, ground_s, n_bld, km, "U-Net (this work)",
                  os.path.join(a.out, f"flood_{key}.gif"), a.fps, a.px, a.max_rise, k, a.zwolnij)
        r_(f"  Animacja: {time.time() - t3:.0f} s. Lacznie: {time.time() - t0:.0f} s")

    with open(os.path.join(a.out, "podsumowanie.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(raport) + "\n")
    print(f"\nZapisano wyniki w folderze {a.out}")


if __name__ == "__main__":
    main()
