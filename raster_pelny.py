"""
raster_pelny.py
---------------
precompute.py wyrzuca kafelki bez budynkow (maska < 200 px) i prawie plaskie, dlatego w siatce
sa luki (woda, parki, pola), a bloki 2x2 / 4x4 skladane z takich wycinkow maja dziury.

Ten skrypt zapisuje PELNY znormalizowany raster NMPT (bez filtrowania kafelkow), tak samo
oczyszczony i znormalizowany jak w precompute.py (te same percentyle 2 i 98 liczone na calym
rastrze z paddingiem), jako 16-bitowy plik:
    patches_<miasto>_raster.npy    (wysokosc, szerokosc) uint16, wartosc/65535 = znormalizowana 0..1
    patches_<miasto>_raster.json   uklad, transformacja, rozmiar siatki kafelkow
Aplikacja (app.py) wycina z niego bloki bez luk. Pliki .npy i _pozycje.json zostaja bez zmian
(potrzebne sa do wskazania, ktore bloki lezą w miescie).

Uruchom raz, w folderze z plikami .tif (potrzeba ok. 3-4 GB wolnego RAM dla Warszawy):
    python raster_pelny.py                 # wszystkie miasta z listy nizej
    python raster_pelny.py warszawa        # tylko wybrane
Potem skopiuj oba pliki (.npy i .json) na serwer obok patches_<miasto>_nmt.npy.
Rozmiar pliku: ok. 2 bajty na piksel (Warszawa ok. 0,7 GB).
"""
import json
import sys
from pathlib import Path

import numpy as np
import rasterio

PATCH = 256
SKALA = 65535

# prefix -> (NMPT .tif, maska .tif) - dokladnie jak w precompute.py
MIASTA = {
    "poznan":    ("NMPT_POZNAN_CALOSC.tif",    "idealna_maska_budynkow.tif"),
    "bydgoszcz": ("NMPT_BYDGOSZCZ_CALOSC.tif", "idealna_maska_budynkow_bydgoszcz.tif"),
    "warszawa":  ("NMPT_WARSZAWA_CALOSC.tif",  "WARSZAWA_maska_budynkow.tif"),
    "wroclaw":   ("NMPT_WROCLAW_CALOSC.tif",   "WROCLAW_maska_budynkow.tif"),
}


def przetworz(prefix, nmt_tif, mask_tif, folder=Path(".")):
    if not Path(nmt_tif).exists() or not Path(mask_tif).exists():
        print(f"[{prefix}] pomijam - brak {nmt_tif} lub {mask_tif}")
        return
    wyjscie = folder / f"patches_{prefix}_raster.npy"
    meta_plik = folder / f"patches_{prefix}_raster.json"
    print(f"[{prefix}] wczytuje {nmt_tif} ...")

    with rasterio.open(nmt_tif) as src:
        nmt = src.read(1).astype(np.float32)
        transform, crs = src.transform, src.crs
    with rasterio.open(mask_tif) as src:
        mh, mw = src.height, src.width

    # dokladnie jak precompute.py
    nmt[nmt < -100] = np.nan
    nmt = np.nan_to_num(nmt, nan=float(np.nanmean(nmt)), copy=False)
    h, w = min(nmt.shape[0], mh), min(nmt.shape[1], mw)
    nmt = nmt[:h, :w]
    pad_h = (PATCH - h % PATCH) % PATCH
    pad_w = (PATCH - w % PATCH) % PATCH
    nmt = np.pad(nmt, ((0, pad_h), (0, pad_w)), mode="reflect")
    p2, p98 = np.percentile(nmt, 2), np.percentile(nmt, 98)
    nmt -= p2
    nmt /= (p98 - p2 + 1e-6)
    np.clip(nmt, 0, 1, out=nmt)

    nmt *= SKALA
    np.rint(nmt, out=nmt)
    u16 = nmt.astype(np.uint16)
    del nmt
    np.save(wyjscie, u16)

    ny, nx = u16.shape[0] // PATCH, u16.shape[1] // PATCH
    meta = {
        "plik_tif": str(nmt_tif), "crs": str(crs or "EPSG:2180 (zalozone)"),
        "transform": list(transform)[:6], "patch_px": PATCH, "res_m": abs(transform.a),
        "wysokosc_px": int(u16.shape[0]), "szerokosc_px": int(u16.shape[1]),
        "siatka": [ny, nx], "p2": float(p2), "p98": float(p98), "skala": SKALA,
    }
    meta_plik.write_text(json.dumps(meta))
    print(f"[{prefix}] zapisano {wyjscie.name} ({u16.nbytes / 1024**2:.0f} MB), siatka {ny} x {nx} kafelkow")

    sprawdz(prefix, folder, u16)


def sprawdz(prefix, folder, u16):
    """Porownuje kilka wycinkow z patches_<miasto>_nmt.npy z odpowiadajacym im fragmentem rastra."""
    pozycje = folder / f"patches_{prefix}_pozycje.json"
    npy = next((folder / n for n in (f"patches_{prefix}_nmt.npy", f"patches_{prefix}_nmpt.npy")
                if (folder / n).exists()), None)
    if not pozycje.exists() or npy is None:
        print(f"[{prefix}] (pomijam kontrole: brak _pozycje.json lub .npy)")
        return
    poz = json.loads(pozycje.read_text())
    saved = np.load(npy, mmap_mode="r")
    rk = poz["rzad_kolumna"]
    idx = [i for i, p in enumerate(rk) if p][::max(1, len(rk) // 25)][:25]
    najgorsze = 0.0
    for i in idx:
        py, px = rk[i]
        frag = u16[py * PATCH:(py + 1) * PATCH, px * PATCH:(px + 1) * PATCH].astype(np.float32) / SKALA
        najgorsze = max(najgorsze, float(np.abs(frag - np.asarray(saved[i], dtype=np.float32)).max()))
    ocena = "OK" if najgorsze < 1e-3 else "UWAGA: raster nie zgadza sie z .npy (inne pliki .tif?)"
    print(f"[{prefix}] kontrola {len(idx)} wycinkow: najwieksza roznica {najgorsze:.2e}  -> {ocena}")


if __name__ == "__main__":
    wybrane = [a.lower() for a in sys.argv[1:]] or list(MIASTA)
    for prefix in wybrane:
        if prefix not in MIASTA:
            print(f"Nieznane miasto: {prefix} (dostepne: {', '.join(MIASTA)})")
            continue
        przetworz(prefix, *MIASTA[prefix])
