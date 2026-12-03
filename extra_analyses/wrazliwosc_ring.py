"""
wrazliwosc_ring.py - ZADANIE 1: wrazliwosc kryterium pierscienia na prog RING_FRAC.

Dla czterech kadrow z publikacji (te same kadry, poziomy poczatkowe i maska sieci co w
gify_miasta.py --model, z ktorego pochodza liczby w tekscie) liczy liczbe zalanych budynkow
dla RING_FRAC = 0.10 / 0.15 / 0.25 (RING_PX = 3, reszta bez zmian) przy +4, +6, +7, +8 m
oraz prog: najwiekszy skok liczby zalanych budynkow miedzy kolejnymi krokami co 10 cm.

animacja_miasto.py nie jest zmieniany: prog podajemy jawnie przez am.flooded_buildings(..., frac=...).
Najpierw sprawdza, czy dla 0.15 wychodza liczby z publikacji; jesli nie - przerywa.

Uruchom:  python poprawki_promotor/wrazliwosc_ring.py
Wynik:    poprawki_promotor/wrazliwosc_ring.csv, poprawki_promotor/wrazliwosc_ring_krzywe.csv
"""
import csv
import os

import numpy as np

import wspolne as W

am, gm = W.am, W.gm
FRACS = (0.10, 0.15, 0.25)
RISES_POKAZ = (4.0, 6.0, 7.0, 8.0)
PUBLIKACJA = {"poznan": (3, 28, 318, 384), "bydgoszcz": (84, 151, 184, 195),
              "wroclaw": (3, 107, 153, 157), "warszawa": (2, 30, 552, 639)}
RING_PX = 3


def main():
    assert am.RING_PX == RING_PX, "RING_PX w animacja_miasto.py jest inny niz 3"
    rises = np.round(np.arange(0.0, 8.0 + 1e-9, 0.1), 3)          # jak gify_miasta.py (--max-rise 8 --step 0.1)
    pred = gm.zaladuj_model()
    wyniki, krzywe = [], []
    for m in W.KOLEJNOSC:
        terrain, mask, base, km = W.kadr_i_maska(m, pred)
        print(f"\n=== {W.NAZWA_EN[m]}: kadr {km:g} km, poziom {base:.2f} m n.p.m. ===")
        ground, seed = W.przygotuj(terrain, mask, base)
        bi = am.precompute_buildings(mask > 0.5, ring_px=RING_PX)
        n_bld = int(bi["valid"].sum())
        n = {f: [] for f in FRACS}
        for i, r in enumerate(rises):
            fl = am.compute_flood_mask(ground, base + float(r), seed)
            for f in FRACS:
                n[f].append(int(am.flooded_buildings(bi, fl, frac=f).sum()) if fl.any() else 0)
            print(f"    poziomy: {i + 1}/{len(rises)}", end="\r")
        print()
        idx = [int(np.argmin(np.abs(rises - x))) for x in RISES_POKAZ]

        spr = tuple(n[0.15][i] for i in idx)
        if spr != PUBLIKACJA[m]:
            raise SystemExit(f"STOP: {W.NAZWA_EN[m]} dla RING_FRAC=0.15 daje {spr}, a w publikacji jest "
                             f"{PUBLIKACJA[m]}. Nie licze dalej - trzeba najpierw ustalic przyczyne.")
        print(f"  RING_FRAC=0.15: {spr} = publikacja OK (budynki: {n_bld})")

        for f in FRACS:
            d = np.diff(n[f])
            j = int(d.argmax())
            wyniki.append({"miasto": W.NAZWA_EN[m], "kadr_km": km, "poziom_pocz_m": base, "ring_px": RING_PX,
                           "ring_frac": f, "budynki": n_bld,
                           **{f"zalane_+{x:g}m": n[f][i] for x, i in zip(RISES_POKAZ, idx)},
                           "prog_od_m": float(rises[j]), "prog_do_m": float(rises[j + 1]),
                           "skok_budynkow": int(d[j])})
        for i, r in enumerate(rises):
            krzywe.append({"miasto": W.NAZWA_EN[m], "rise_m": f"{r:.1f}",
                           **{f"zalane_frac_{f:.2f}": n[f][i] for f in FRACS}})

    path = os.path.join(W.OUT, "wrazliwosc_ring.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(wyniki[0]))
        w.writeheader()
        w.writerows(wyniki)
    with open(os.path.join(W.OUT, "wrazliwosc_ring_krzywe.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(krzywe[0]))
        w.writeheader()
        w.writerows(krzywe)

    print("\nLiczba zalanych budynkow (RING_PX = 3); prog = najwiekszy skok miedzy krokami co 10 cm")
    print(f"{'miasto':10s} {'frac':>5s} {'bud.':>5s} {'+4':>5s} {'+6':>5s} {'+7':>5s} {'+8':>5s}   prog [m]       skok")
    for r in wyniki:
        print(f"{r['miasto']:10s} {r['ring_frac']:5.2f} {r['budynki']:5d} {r['zalane_+4m']:5d} {r['zalane_+6m']:5d} "
              f"{r['zalane_+7m']:5d} {r['zalane_+8m']:5d}   +{r['prog_od_m']:.1f} -> +{r['prog_do_m']:.1f}   {r['skok_budynkow']:+5d}")
    print(f"\nZapisano {path}")


if __name__ == "__main__":
    main()
