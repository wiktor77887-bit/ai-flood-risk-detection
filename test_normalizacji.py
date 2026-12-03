"""
Test: czy normalizacja kadru (jak w aplikacji) zmienia jakosc wykrywania budynkow wzgledem
normalizacji calym miastem (jak w treningu, precompute.py).

Uruchom w folderze z plikami:
    python test_normalizacji.py
    python test_normalizacji.py --crops 12 --crop-m 1000

Wymaga: torch, segmentation_models_pytorch, rasterio, numpy (jak do treningu).
Nic nie zapisuje poza wynikiem na ekranie. Nie zmienia zadnych plikow.

Co robi:
  1. Wczytuje NMPT i maske Warszawy (surowe .tif, NIE .npy).
  2. Liczy percentyle 2 i 98 calego miasta (z probkowania co 4. piksel) - tak jak trening.
  3. Losuje kadry (domyslnie 1000 x 1000 m = 2000 x 2000 px, jak w aplikacji) z zabudowa.
  4. Dla kazdego kadru uruchamia siec dwa razy:
        A) normalizacja percentylami CALEGO MIASTA (jak w treningu)
        B) normalizacja percentylami KADRU            (jak teraz w aplikacji, predict_mask)
     tym samym kafelkowaniem 512 px z zakladka 32 px i progiem 0,5.
  5. Porownuje z maska BDOT10k: IoU (TP/(TP+FP+FN), liczone lacznie).
"""
import argparse
import numpy as np
import torch
import rasterio
from rasterio.windows import Window
import segmentation_models_pytorch as smp


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--nmpt", default="NMPT_WARSZAWA_CALOSC.tif")
    p.add_argument("--mask", default="WARSZAWA_maska_budynkow.tif")
    p.add_argument("--model", default="best_model.pth")
    p.add_argument("--crops", type=int, default=12, help="liczba losowych kadrow")
    p.add_argument("--crop-m", type=float, default=1000.0, help="bok kadru w metrach (0,5 m/px)")
    p.add_argument("--min-bld", type=float, default=0.005, help="min. udzial budynkow w kadrze")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def clean(a, nodata, fill):
    a = a.astype(np.float32)
    a[a < -100] = np.nan
    if nodata is not None:
        a[a == nodata] = np.nan
    return np.nan_to_num(a, nan=fill)


def predict(model, device, norm, tile=512, pad=32):
    """Jak flood_engine.predict_mask, z dopelnieniem do wielokrotnosci 32 (wymaga tego U-Net)."""
    H, W = norm.shape
    padded = np.pad(norm, pad, mode="reflect")
    out = np.zeros((H, W), dtype=np.float32)
    with torch.no_grad():
        for y in range(0, H, tile):
            for x in range(0, W, tile):
                y1, x1 = min(y + tile, H), min(x + tile, W)
                sub = padded[y:y1 + 2 * pad, x:x1 + 2 * pad]
                sh, sw = sub.shape
                ph, pw = (-sh) % 32, (-sw) % 32
                sub_p = np.pad(sub, ((0, ph), (0, pw)), mode="reflect")
                t = torch.from_numpy(sub_p).float()[None, None].to(device)
                prob = torch.sigmoid(model(t))[0, 0].cpu().numpy()[:sh, :sw]
                out[y:y1, x:x1] = prob[pad:pad + (y1 - y), pad:pad + (x1 - x)] > 0.5
    return out


def iou_counts(pred, mask):
    p, m = pred > 0.5, mask > 0.5
    return (p & m).sum(), (p & ~m).sum(), (~p & m).sum()


def main():
    a = parse()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Urzadzenie: {device}")

    model = smp.Unet("resnet34", in_channels=1, classes=1, encoder_weights=None).to(device)
    ck = torch.load(a.model, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    side = int(round(a.crop_m / 0.5))
    with rasterio.open(a.nmpt) as sn, rasterio.open(a.mask) as sm:
        H, W = min(sn.height, sm.height), min(sn.width, sm.width)
        nod_n, nod_m = sn.nodata, sm.nodata
        print(f"Raster: {W} x {H} px, kadr: {side} x {side} px")

        # percentyle calego miasta (probkowanie co 4. piksel; trening liczyl na pelnym pliku)
        ov = sn.read(1, out_shape=(H // 4, W // 4), window=Window(0, 0, W, H),
                     resampling=rasterio.enums.Resampling.nearest)
        ov = ov.astype(np.float32)
        ov[ov < -100] = np.nan
        if nod_n is not None:
            ov[ov == nod_n] = np.nan
        city_mean = float(np.nanmean(ov))
        ov = np.nan_to_num(ov, nan=city_mean)
        c2, c98 = np.percentile(ov, (2, 98))
        print(f"Percentyle calego miasta: p2 = {c2:.2f} m, p98 = {c98:.2f} m (rozstep {c98 - c2:.2f} m)\n")

        rng = np.random.default_rng(a.seed)
        tot_a = np.zeros(3)
        tot_b = np.zeros(3)
        done, tries = 0, 0
        print(f"{'kadr':>4} {'bud.%':>6} {'p2':>7} {'p98':>7} {'rozstep':>8} {'IoU miasto':>11} {'IoU kadr':>9}")
        while done < a.crops and tries < 800:
            tries += 1
            r = int(rng.integers(0, H - side))
            c = int(rng.integers(0, W - side))
            win = Window(c, r, side, side)
            mask = sm.read(1, window=win).astype(np.float32)
            mask[mask == 255] = 0
            if nod_m is not None:
                mask[mask == nod_m] = 0
            mask = (mask > 0).astype(np.float32)
            if mask.mean() < a.min_bld:
                continue
            ter = clean(sn.read(1, window=win), nod_n, city_mean)

            k2, k98 = np.percentile(ter, (2, 98))
            norm_city = np.clip((ter - c2) / (c98 - c2 + 1e-6), 0, 1).astype(np.float32)
            norm_crop = np.clip((ter - k2) / (k98 - k2 + 1e-6), 0, 1).astype(np.float32)

            ca = iou_counts(predict(model, device, norm_city), mask)
            cb = iou_counts(predict(model, device, norm_crop), mask)
            tot_a += ca
            tot_b += cb
            ia = ca[0] / (sum(ca) + 1e-6)
            ib = cb[0] / (sum(cb) + 1e-6)
            done += 1
            print(f"{done:>4} {mask.mean() * 100:>6.1f} {k2:>7.2f} {k98:>7.2f} {k98 - k2:>8.2f} "
                  f"{ia:>10.1%} {ib:>9.1%}")

    iou_a = tot_a[0] / (tot_a.sum() + 1e-6)
    iou_b = tot_b[0] / (tot_b.sum() + 1e-6)
    print("\n=== PODSUMOWANIE (IoU liczone lacznie po wszystkich kadrach) ===")
    print(f"Normalizacja calym miastem (trening):  {iou_a:.2%}")
    print(f"Normalizacja kadrem (aplikacja dzis):  {iou_b:.2%}")
    print(f"Roznica (kadr - miasto):               {(iou_b - iou_a) * 100:+.2f} pp")
    print("\nUwagi: kadry losowane z udzialem budynkow >= "
          f"{a.min_bld:.1%}; wynik zalezy od seed ({a.seed}) i liczby kadrow ({a.crops}).")


if __name__ == "__main__":
    main()
