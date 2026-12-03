"""
pozycje_patchy.py
-----------------
precompute.py sortuje kafelki malejaco po liczbie pikseli budynkow, wiec numer
wycinka w patches_<miasto>_nmt.npy NIE mowi, gdzie ten wycinek lezy. Ten skrypt
odtwarza pozycje: liczy te same kafelki 256x256 z pliku NMPT (identyczne
czyszczenie, padding i normalizacja jak w precompute.py), dopasowuje je trescia
do wycinkow z .npy i zapisuje obok pliku
    patches_<miasto>_pozycje.json
z narozami kazdego wycinka w WGS84. Aplikacja rysuje z niego siatke.

Uruchom raz (w folderze z plikami .tif i .npy):
    python pozycje_patchy.py                 # wszystkie miasta z listy nizej
    python pozycje_patchy.py poznan warszawa # tylko wybrane

Maska budynkow jest potrzebna tylko po to, zeby odczytac jej rozmiar
(precompute przycina raster do mniejszego z dwoch).
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform

PATCH = 256

# prefix -> (NMPT .tif, maska .tif) - dokladnie jak w precompute.py
MIASTA = {
    "poznan":    ("NMPT_POZNAN_CALOSC.tif",    "idealna_maska_budynkow.tif"),
    "bydgoszcz": ("NMPT_BYDGOSZCZ_CALOSC.tif", "idealna_maska_budynkow_bydgoszcz.tif"),
    "warszawa":  ("NMPT_WARSZAWA_CALOSC.tif",  "WARSZAWA_maska_budynkow.tif"),
    "wroclaw":   ("NMPT_WROCLAW_CALOSC.tif",   "WROCLAW_maska_budynkow.tif"),
}


def klucz(a, dokladnosc=None):
    if dokladnosc is not None:
        a = np.round(a, dokladnosc)
    return hashlib.blake2b(np.ascontiguousarray(a, dtype=np.float32).tobytes(),
                           digest_size=16).digest()


def przygotuj_raster(nmt_tif, mask_tif):
    """Te same kroki co precompute.py: czyszczenie, przyciecie, padding, normalizacja."""
    with rasterio.open(nmt_tif) as src:
        nmt = src.read(1).astype(np.float32)
        transform, crs = src.transform, src.crs
    with rasterio.open(mask_tif) as src:
        mh, mw = src.height, src.width

    nmt[nmt < -100] = np.nan
    nmt = np.nan_to_num(nmt, nan=float(np.nanmean(nmt)))
    h, w = min(nmt.shape[0], mh), min(nmt.shape[1], mw)
    nmt = nmt[:h, :w]
    pad_h = (PATCH - h % PATCH) % PATCH
    pad_w = (PATCH - w % PATCH) % PATCH
    nmt = np.pad(nmt, ((0, pad_h), (0, pad_w)), mode="reflect")
    p2, p98 = np.percentile(nmt, 2), np.percentile(nmt, 98)
    nmt = np.clip((nmt - p2) / (p98 - p2 + 1e-6), 0, 1)
    return nmt, transform, crs


def rogi_wgs84(transform, crs, py, px):
    """Narozniki kafelka (NW, NE, SE, SW) jako [lon, lat]."""
    r0, c0 = py * PATCH, px * PATCH
    pts = [(c0, r0), (c0 + PATCH, r0), (c0 + PATCH, r0 + PATCH), (c0, r0 + PATCH)]
    xs = [transform * p for p in pts]
    lon, lat = warp_transform(crs or "EPSG:2180", "EPSG:4326",
                              [x for x, _ in xs], [y for _, y in xs])
    return [[round(lo, 6), round(la, 6)] for lo, la in zip(lon, lat)]


def przetworz(prefix, nmt_tif, mask_tif, folder=Path(".")):
    npy = None
    for nazwa in (f"patches_{prefix}_nmt.npy", f"patches_{prefix}_nmpt.npy"):
        if (folder / nazwa).exists():
            npy = folder / nazwa
            break
    if npy is None or not Path(nmt_tif).exists() or not Path(mask_tif).exists():
        print(f"[{prefix}] pomijam - brak .npy lub .tif")
        return

    saved = np.load(npy, mmap_mode="r")
    if saved.ndim != 3:
        print(f"[{prefix}] {npy.name} to pojedynczy raster, siatka niepotrzebna")
        return
    print(f"[{prefix}] {npy.name}: {saved.shape[0]} wycinkow; licze kafelki z {nmt_tif} ...")

    nmt, transform, crs = przygotuj_raster(nmt_tif, mask_tif)
    ny, nx = nmt.shape[0] // PATCH, nmt.shape[1] // PATCH

    dokladne, zaokraglone = {}, {}
    for py in range(ny):
        for px in range(nx):
            p = nmt[py * PATCH:(py + 1) * PATCH, px * PATCH:(px + 1) * PATCH]
            dokladne.setdefault(klucz(p), []).append((py, px))
            zaokraglone.setdefault(klucz(p, 3), []).append((py, px))

    uzyte, pozycje, nieznalezione = set(), [], 0
    for i in range(saved.shape[0]):
        p = np.asarray(saved[i], dtype=np.float32)
        kandydaci = dokladne.get(klucz(p)) or zaokraglone.get(klucz(p, 3)) or []
        wybor = next((c for c in kandydaci if c not in uzyte), None)
        if wybor is None:
            pozycje.append(None)
            nieznalezione += 1
            continue
        uzyte.add(wybor)
        pozycje.append(wybor)

    wynik = {
        "plik_npy": npy.name, "crs": str(crs or "EPSG:2180 (zalozone)"),
        "patch_px": PATCH, "res_m": abs(transform.a),
        "n": int(saved.shape[0]), "siatka": [ny, nx],
        "rzad_kolumna": [list(p) if p else None for p in pozycje],
        "rogi": [rogi_wgs84(transform, crs, *p) if p else None for p in pozycje],
    }
    out = npy.with_name(f"patches_{prefix}_pozycje.json")
    out.write_text(json.dumps(wynik))
    ok = saved.shape[0] - nieznalezione
    print(f"[{prefix}] dopasowano {ok}/{saved.shape[0]} -> {out.name}")
    if nieznalezione:
        print(f"   UWAGA: {nieznalezione} wycinkow nie znaleziono - "
              "sprawdz czy .npy powstal z tych samych plikow .tif co tutaj.")


if __name__ == "__main__":
    wybrane = [a.lower() for a in sys.argv[1:]] or list(MIASTA)
    for prefix in wybrane:
        if prefix not in MIASTA:
            print(f"Nieznane miasto: {prefix} (dostepne: {', '.join(MIASTA)})")
            continue
        przetworz(prefix, *MIASTA[prefix])
