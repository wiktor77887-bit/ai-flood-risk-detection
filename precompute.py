"""
URUCHOM TO RAZ PRZED TRENINGIEM.
Wycina wszystkie kafelki z plików .tif i zapisuje do szybkich plików .npy.
Kafelki są sortowane malejąco pod kątem liczby zabudowań (pikseli budynków w masce).
Potem trening ładuje gotowe kafelki zamiast czytać gigantyczny plik przy każdej epoce.
"""

import rasterio
import numpy as np
from pathlib import Path

def precompute(nmt_file, mask_file, out_prefix, patch_size=256):
    out_nmt  = Path(f"{out_prefix}_nmt.npy")
    out_mask = Path(f"{out_prefix}_mask.npy")

    if out_nmt.exists() and out_mask.exists():
        print(f"✅ {out_prefix} - już istnieje, pomijam.")
        return

    print(f"⏳ Przetwarzam {nmt_file}...")

    with rasterio.open(nmt_file) as src:
        nmt = src.read(1).astype(np.float32)
    with rasterio.open(mask_file) as src:
        mask = src.read(1).astype(np.float32)

    # Czyszczenie danych
    nmt[nmt < -100] = np.nan
    nmt = np.nan_to_num(nmt, nan=float(np.nanmean(nmt)))
    mask[mask == 255] = 0

    h = min(nmt.shape[0], mask.shape[0])
    w = min(nmt.shape[1], mask.shape[1])
    nmt  = nmt [:h, :w]
    mask = mask[:h, :w]

    # Padding
    pad_h = (patch_size - h % patch_size) % patch_size
    pad_w = (patch_size - w % patch_size) % patch_size
    nmt  = np.pad(nmt,  ((0, pad_h), (0, pad_w)), mode='reflect')
    mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode='constant', constant_values=0)

    # Globalna normalizacja (raz na cały plik)
    p2, p98 = np.percentile(nmt, 2), np.percentile(nmt, 98)
    nmt = np.clip((nmt - p2) / (p98 - p2 + 1e-6), 0, 1)

    # Wycinamy wszystkie kafelki
    patches_y = nmt.shape[0] // patch_size
    patches_x = nmt.shape[1] // patch_size
    n_patches = patches_y * patches_x

    all_nmt  = np.empty((n_patches, patch_size, patch_size), dtype=np.float32)
    all_mask = np.empty((n_patches, patch_size, patch_size), dtype=np.float32)

    idx = 0
    for py in range(patches_y):
        for px in range(patches_x):
            y = py * patch_size
            x = px * patch_size
            all_nmt [idx] = nmt [y:y+patch_size, x:x+patch_size]
            all_mask[idx] = mask[y:y+patch_size, x:x+patch_size]
            idx += 1

    # ==========================================
    # FILTROWANIE PUSTYCH / ŚMIECIOWYCH KAFELKÓW
    # ==========================================
    valid_indices = []
    removed_flat  = 0
    removed_empty = 0

    for i in range(n_patches):
        patch = all_nmt[i]

        # Odrzuć kafelki prawie płaskie (padding lub jednolity teren)
        if patch.std() < 0.01:
            removed_flat += 1
            continue

        # Odrzuć kafelki bez budynków (mniej niż 200 pikseli)
        if all_mask[i].sum() < 200:
            removed_empty += 1
            continue

        valid_indices.append(i)

    valid_indices = np.array(valid_indices)
    all_nmt  = all_nmt [valid_indices]
    all_mask = all_mask[valid_indices]

    # ==========================================
    # SORTOWANIE MALEJĄCO (ILOŚĆ BUDYNKÓW)
    # ==========================================
    # Sumujemy wartości maski dla każdego kafelka (oś H i W)
    mask_sums = all_mask.sum(axis=(1, 2))
    
    # Pobieramy indeksy w kolejności malejącej
    sorted_idx = np.argsort(mask_sums)[::-1]
    
    # Przebudowujemy macierze na podstawie posortowanych indeksów
    all_nmt  = all_nmt[sorted_idx]
    all_mask = all_mask[sorted_idx]

    n_valid = len(valid_indices)
    print(f"   Kafelki łącznie:     {n_patches}")
    print(f"   Usunięto płaskich:   {removed_flat}  (padding / jednolity teren)")
    print(f"   Usunięto bez budynk: {removed_empty} (maska pusta)")
    print(f"   Pozostało:           {n_valid} kafelków ✅")

    np.save(out_nmt,  all_nmt)
    np.save(out_mask, all_mask)
    print(f"✅ Zapisano {n_valid} kafelków → {out_nmt}, {out_mask}")
    print(f"   Rozmiar NMT:  {out_nmt.stat().st_size  / 1024**2:.1f} MB")
    print(f"   Rozmiar Mask: {out_mask.stat().st_size / 1024**2:.1f} MB\n")


if __name__ == "__main__":
    precompute("NMPT_POZNAN_CALOSC.tif",    "idealna_maska_budynkow.tif",            "patches_poznan")
    precompute("NMPT_BYDGOSZCZ_CALOSC.tif", "idealna_maska_budynkow_bydgoszcz.tif", "patches_bydgoszcz")
    precompute("NMPT_WARSZAWA_CALOSC.tif",   "WARSZAWA_maska_budynkow.tif",           "patches_warszawa")
    precompute("NMPT_WROCLAW_CALOSC.tif",    "WROCLAW_maska_budynkow.tif",            "patches_wroclaw")
    print("🎉 Gotowe! Teraz uruchom V3_AGENT.py")