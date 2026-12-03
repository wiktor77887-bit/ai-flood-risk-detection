"""
tlo_krakow.py - ZADANIE 2: test tla (falszywe alarmy na kafelkach odrzuconych przy precompute) dla Krakowa.

Ten sam test co krok 3 w diagnoza_modelu.py: 150 losowych kafelkow 256x256, ktorych NIE ma w .npy
(odrzucone przez precompute.py: prawie plaskie albo < 200 px budynkow), predykcja best_model.pth
(prog 0.5), sredni odsetek pikseli oznaczonych jako budynek.

Losowanie: dokladnie ta sama sekwencja co w diagnoza_modelu.py - random.seed(0), potem krok 1
(random.sample po 10000 kafelkow dla poznan, bydgoszcz, wroclaw, warszawa), potem krok 3 dla tych
czterech miast. Krakow losujemy jako piate miasto w kroku 3 (dzieki temu wartosci pozostalych miast
sa identyczne jak w publikacji). Dla kontroli wypisujemy tez wariant "Krakow sam, swiezy seed 0"
oraz srednia po WSZYSTKICH odrzuconych kafelkach Krakowa.

Krakow nie ma patches_krakow_raster.npy / _pozycje.json, wiec liste odrzuconych kafelkow i raster
odtwarzamy tu w pamieci tymi samymi krokami co precompute.py (czyszczenie, przyciecie, padding,
normalizacja p2-p98, filtr) i raster_pelny.py (zapis do uint16). Nic nie jest zapisywane obok .npy.
Kontrola: liczba kafelkow, ktore przechodza filtr, musi byc rowna liczbie kafelkow w patches_krakow_nmt.npy.

Uruchom:  python poprawki_promotor/tlo_krakow.py
Wynik:    poprawki_promotor/tlo_krakow.txt (jedna liczba: sredni % pikseli),
          poprawki_promotor/tlo_krakow_szczegoly.txt (kontrole i pozostale miasta)
"""
import json
import os
import random
import sys
from pathlib import Path

TU = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.dirname(TU))
sys.path.insert(0, os.getcwd())

import numpy as np  # noqa: E402
import rasterio  # noqa: E402
import diagnoza_modelu as dm  # noqa: E402  (import wywoluje random.seed(0), jak przy uruchomieniu skryptu)
import pozycje_patchy as pp  # noqa: E402

PATCH, SKALA16 = dm.PATCH, dm.SKALA16
PUBLIKACJA = {"warszawa": 0.07, "poznan": 0.17, "wroclaw": 0.60, "bydgoszcz": 1.28}


def puste_miasta(m):
    """Jak w diagnoza_modelu.py, krok 3."""
    p = json.loads(Path(f"patches_{m}_pozycje.json").read_text())
    meta = json.loads(Path(f"patches_{m}_raster.json").read_text())
    obecne = {tuple(x) for x in p["rzad_kolumna"] if x}
    ny, nx = meta["siatka"]
    return [(y, x) for y in range(ny) for x in range(nx) if (y, x) not in obecne], \
        np.load(f"patches_{m}_raster.npy", mmap_mode="r")


def krakow_raster():
    """Raster uint16 i lista odrzuconych kafelkow Krakowa (precompute.py + raster_pelny.py w pamieci)."""
    nmt, _, _ = pp.przygotuj_raster("NMPT_KRAKOW_CALOSC.tif", "KRAKOW_maska_budynkow.tif")
    with rasterio.open("KRAKOW_maska_budynkow.tif") as src:
        mask = src.read(1).astype(np.float32)
    mask[mask == 255] = 0
    h = min(nmt.shape[0], mask.shape[0])
    w = min(nmt.shape[1], mask.shape[1])
    mask = mask[:h, :w]
    mask = np.pad(mask, ((0, nmt.shape[0] - h), (0, nmt.shape[1] - w)), mode="constant", constant_values=0)
    ny, nx = nmt.shape[0] // PATCH, nmt.shape[1] // PATCH
    puste, n_ok = [], 0
    for y in range(ny):
        for x in range(nx):
            t = nmt[y * PATCH:(y + 1) * PATCH, x * PATCH:(x + 1) * PATCH]
            mk = mask[y * PATCH:(y + 1) * PATCH, x * PATCH:(x + 1) * PATCH]
            if t.std() < 0.01 or mk.sum() < 200:          # filtr z precompute.py
                puste.append((y, x))
            else:
                n_ok += 1
    n_npy = len(np.load("patches_krakow_nmt.npy", mmap_mode="r"))
    if n_ok != n_npy:
        raise SystemExit(f"STOP: filtr daje {n_ok} kafelkow Krakowa, a patches_krakow_nmt.npy ma {n_npy}. "
                         "Raster Krakowa nie zgadza sie z .npy - nie licze dalej.")
    u16 = np.rint(nmt * SKALA16).astype(np.uint16)          # jak raster_pelny.py
    return puste, u16, (ny, nx), n_ok


def odsetek(model, raster, lista):
    kaf = np.stack([np.asarray(raster[y * PATCH:(y + 1) * PATCH, x * PATCH:(x + 1) * PATCH],
                               dtype=np.float32) / SKALA16 for y, x in lista])
    return dm.predykcja(model, kaf).mean(axis=(1, 2))


def main():
    # random.seed(0) zostal wywolany przy imporcie diagnoza_modelu - stan jak na starcie tamtego skryptu
    for m in dm.MIASTA:                                     # krok 1: zuzycie generatora jak w diagnoza_modelu
        n = len(np.load(f"patches_{m}_nmt.npy", mmap_mode="r"))
        random.sample(range(n), min(dm.N_KAFELKOW, n))
    model = dm.wczytaj_model("best_model.pth")

    wyn = {}
    for m in dm.MIASTA:                                     # krok 3 dla czterech miast
        puste, raster = puste_miasta(m)
        wyb = random.sample(puste, min(dm.N_PUSTYCH, len(puste)))
        o = odsetek(model, raster, wyb)
        wyn[m] = (100 * o.mean(), int((o > 0.01).sum()), len(wyb), len(puste))
        print(f"{m:10s} {100 * o.mean():.2f}% (publikacja {PUBLIKACJA[m]:.2f}%), {wyn[m][1]} kafelkow z >1%")

    print("Krakow: odtwarzam raster i liste odrzuconych kafelkow...")
    puste_k, u16, siatka, n_ok = krakow_raster()
    stan = random.getstate()
    wyb = random.sample(puste_k, min(dm.N_PUSTYCH, len(puste_k)))     # Krakow jako piate miasto w kroku 3
    o = odsetek(model, u16, wyb)
    glowny = (100 * o.mean(), int((o > 0.01).sum()))

    random.seed(0)                                           # wariant kontrolny: Krakow sam, swiezy seed 0
    o2 = odsetek(model, u16, random.sample(puste_k, min(dm.N_PUSTYCH, len(puste_k))))
    random.setstate(stan)
    o_all = np.concatenate([odsetek(model, u16, puste_k[i:i + 64]) for i in range(0, len(puste_k), 64)])

    Path(TU, "tlo_krakow.txt").write_text(f"{glowny[0]:.2f}\n", encoding="utf-8")
    linie = [
        "Krakow - test tla (jak diagnoza_modelu.py, krok 3): sredni % pikseli oznaczonych jako budynek",
        f"na {min(dm.N_PUSTYCH, len(puste_k))} losowych kafelkach odrzuconych przy precompute "
        f"(z {len(puste_k)} odrzuconych; siatka {siatka[0]}x{siatka[1]}, w .npy {n_ok}).",
        f"  wynik glowny (seed 0, sekwencja diagnoza_modelu.py, Krakow jako 5. miasto): {glowny[0]:.2f}%, "
        f"{glowny[1]} kafelkow z >1% pikseli",
        f"  kontrola: Krakow sam, swiezy random.seed(0): {100 * o2.mean():.2f}%",
        f"  kontrola: wszystkie {len(puste_k)} odrzucone kafelki: {100 * o_all.mean():.2f}%, "
        f"{int((o_all > 0.01).sum())} kafelkow z >1%",
        "",
        "Pozostale miasta (ta sama sekwencja losowania, odtworzone):",
    ] + [f"  {m:10s} {v[0]:.2f}%  (publikacja {PUBLIKACJA[m]:.2f}%; {v[1]} z {v[2]} kafelkow z >1%)"
         for m, v in wyn.items()]
    Path(TU, "tlo_krakow_szczegoly.txt").write_text("\n".join(linie) + "\n", encoding="utf-8")
    print("\n".join(linie))


if __name__ == "__main__":
    main()
