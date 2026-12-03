"""
wspolne.py - wspolne ustawienia skryptow w poprawki_promotor/.

Skrypty uruchamia sie z dowolnego miejsca; przechodza do folderu repozytorium (tam gdzie NMPT_*.tif),
zeby sciezki wzgledne byly takie same jak w wyniki_symulacji.py / gify_miasta.py.
Niczego w istniejacych plikach nie zmieniaja - tylko importuja ich funkcje.
"""
import os
import sys

TU = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(TU)
os.chdir(REPO)
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402
import gify_miasta as gm  # noqa: E402  (importuje tez wyniki_symulacji, animacja_miasto, flood_engine)

ws, am, fe, MIASTA = gm.ws, gm.am, gm.fe, gm.MIASTA
OUT = TU
FIG = os.path.join(TU, "fig")

# nazwy na rysunkach (po angielsku)
NAZWA_EN = {"poznan": "Poznań", "bydgoszcz": "Bydgoszcz", "wroclaw": "Wrocław", "warszawa": "Warsaw"}
RZEKA_EN = {"poznan": "Warta", "bydgoszcz": "Brda", "wroclaw": "Oder", "warszawa": "Vistula"}
KOLEJNOSC = ["poznan", "bydgoszcz", "wroclaw", "warszawa"]


def kadr_i_maska(m, pred):
    """Ten sam kadr, poziom i maska sieci co w gify_miasta.py --model (liczby w publikacji)."""
    km, cx, cy, base = gm.KADRY[m]
    terrain, bounds, _ = ws.wybierz_kadr(MIASTA[m]["nmpt"], km, (cx, cy))
    mask = fe.predict_mask(terrain, pred)
    return terrain, mask, base, km


def przygotuj(terrain, mask, base):
    """Dokladnie poczatek gm.policz: grunt, ziarno rzeki (z woda za mostami), budynki."""
    ground = am.estimate_ground(terrain, mask)
    seed = am.build_river_seed(ground, base, base + 1.0)
    seed |= gm.woda_za_mostami(ground, base, seed)
    return ground, seed
