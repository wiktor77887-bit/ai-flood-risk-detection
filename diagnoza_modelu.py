"""
diagnoza_modelu.py - ZANIM przetrenujesz model od nowa: sprawdza, dlaczego wykrywa slabo.

Uruchom w folderze z plikami patches_<miasto>_nmt.npy / _mask.npy i best_model.pth:
    python diagnoza_modelu.py                  # model best_model.pth
    python diagnoza_modelu.py inny_model.pth

Co robi (wszystko na losowej probce, kilka minut na CPU/GPU):
  1. IoU, precyzja i czulosc osobno dla kazdego miasta oraz osobno dla kafelkow o malej / sredniej /
     duzej liczbie budynkow (w .npy kafelki sa posortowane malejaco po liczbie pikseli budynkow).
  2. Test wrazliwosci: dodaje do wysokosci stale przesuniecie (+-0.05, +-0.1) i mnozy je (x0.9, x1.1).
     Jesli IoU mocno spada, model uczy sie BEZWZGLEDNYCH wysokosci miasta (normalizacja po calym
     miescie), a nie ksztaltu budynkow, i zle przenosi sie na inne miasta.
  3. Fałszywe alarmy na kafelkach, ktorych NIE ma w .npy (woda, parki, pola - precompute je usunal,
     wiec model ich nigdy nie widzial, a aplikacja z patches_<miasto>_raster.npy je teraz pokazuje).
  4. Obrazek diagnoza_modelu.png z najgorszymi kafelkami: teren | maska urzedowa | predykcja.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import segmentation_models_pytorch as smp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MIASTA = ["poznan", "bydgoszcz", "wroclaw", "warszawa"]
ROLA = {"poznan": "trening", "bydgoszcz": "trening", "wroclaw": "trening", "warszawa": "walidacja"}
N_KAFELKOW = 10000
N_PUSTYCH = 150
PATCH = 256
SKALA16 = 65535
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
random.seed(0)


def wczytaj_model(sciezka):
    ckpt = torch.load(sciezka, map_location=device, weights_only=False)
    stan = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=1, classes=1).to(device)
    model.load_state_dict(stan)
    return model.eval()


@torch.no_grad()
def predykcja(model, kafelki, delta=0.0, skala=1.0, batch=8):
    wyniki = []
    for i in range(0, len(kafelki), batch):
        x = torch.tensor(np.asarray(kafelki[i:i + batch], dtype=np.float32)).unsqueeze(1)
        if delta or skala != 1.0:
            x = torch.clamp(x * skala + delta, 0, 1)
        wyniki.append((torch.sigmoid(model(x.to(device))) > 0.5).cpu().numpy()[:, 0])
    return np.concatenate(wyniki)


def metryki(pred, gt):
    pred, gt = pred.astype(bool), gt > 0.5
    tp = float((pred & gt).sum()); fp = float((pred & ~gt).sum()); fn = float((~pred & gt).sum())
    return tp / (tp + fp + fn + 1e-9), tp / (tp + fp + 1e-9), tp / (tp + fn + 1e-9)


def probka(miasto):
    nmt = np.load(f"patches_{miasto}_nmt.npy", mmap_mode="r")
    maska = np.load(f"patches_{miasto}_mask.npy", mmap_mode="r")
    n = len(nmt)
    idx = sorted(random.sample(range(n), min(N_KAFELKOW, n)))
    return n, np.array(idx), np.asarray(nmt[idx]), np.asarray(maska[idx])


def main():
    plik_modelu = sys.argv[1] if len(sys.argv) > 1 else "best_model.pth"
    model = wczytaj_model(plik_modelu)
    print(f"Model: {plik_modelu} | urzadzenie: {device} | probka: do {N_KAFELKOW} kafelkow na miasto\n")

    dane, najgorsze = {}, []
    print("1) Jakosc na miastach (IoU / precyzja / czulosc):")
    for m in MIASTA:
        if not (Path(f"patches_{m}_nmt.npy").exists() and Path(f"patches_{m}_mask.npy").exists()):
            print(f"   {m}: brak plikow, pomijam")
            continue
        n, idx, nmt, maska = probka(m)
        pred = predykcja(model, nmt)
        dane[m] = (nmt, maska, pred)
        iou, prec, rec = metryki(pred, maska)
        print(f"   {m:10s} ({ROLA[m]:9s}) IoU {iou:.3f} | precyzja {prec:.3f} | czulosc {rec:.3f}")
        # tercyle wg liczby budynkow (indeks w .npy: 0 = najwiecej budynkow)
        kolejnosc = np.argsort(idx)
        trzecia = max(1, len(idx) // 3)
        for nazwa, czesc in (("duzo budynkow", kolejnosc[:trzecia]),
                             ("srednio", kolejnosc[trzecia:2 * trzecia]),
                             ("malo budynkow", kolejnosc[2 * trzecia:])):
            if len(czesc):
                i2, p2, r2 = metryki(pred[czesc], maska[czesc])
                print(f"        {nazwa:14s} IoU {i2:.3f} | precyzja {p2:.3f} | czulosc {r2:.3f}")
        for j in range(len(idx)):
            if maska[j].sum() > 1000:
                najgorsze.append((metryki(pred[j:j + 1], maska[j:j + 1])[0], m, int(idx[j]), j))

    print("\n2) Wrazliwosc na przesuniecie / skale wysokosci (IoU; spadek = model zalezy od bezwzglednej wysokosci):")
    for m in ("warszawa", "poznan"):
        if m not in dane:
            continue
        nmt, maska, _ = dane[m]
        wiersz = []
        for nazwa, kw in (("bez zmian", {}), ("-0.10", {"delta": -0.10}), ("-0.05", {"delta": -0.05}),
                          ("+0.05", {"delta": 0.05}), ("+0.10", {"delta": 0.10}),
                          ("x0.9", {"skala": 0.9}), ("x1.1", {"skala": 1.1})):
            wiersz.append(f"{nazwa} {metryki(predykcja(model, nmt, **kw), maska)[0]:.3f}")
        print(f"   {m:10s} " + " | ".join(wiersz))

    print("\n3) Falszywe alarmy na kafelkach, ktorych nie ma w .npy (woda, parki, pola):")
    for m in MIASTA:
        poz, rj, rn = Path(f"patches_{m}_pozycje.json"), Path(f"patches_{m}_raster.json"), Path(f"patches_{m}_raster.npy")
        if not (poz.exists() and rj.exists() and rn.exists()):
            print(f"   {m}: brak pozycje.json / raster (uruchom raster_pelny.py), pomijam")
            continue
        p = json.loads(poz.read_text()); meta = json.loads(rj.read_text())
        obecne = {tuple(x) for x in p["rzad_kolumna"] if x}
        ny, nx = meta["siatka"]
        puste = [(y, x) for y in range(ny) for x in range(nx) if (y, x) not in obecne]
        puste = random.sample(puste, min(N_PUSTYCH, len(puste)))
        raster = np.load(rn, mmap_mode="r")
        kafelki = np.stack([np.asarray(raster[y * PATCH:(y + 1) * PATCH, x * PATCH:(x + 1) * PATCH],
                                       dtype=np.float32) / SKALA16 for y, x in puste])
        pred = predykcja(model, kafelki)
        odsetek = pred.mean(axis=(1, 2))
        print(f"   {m:10s} {len(puste)} kafelkow: srednio {100 * odsetek.mean():.2f}% pikseli oznaczone jako budynek, "
              f"{int((odsetek > 0.01).sum())} kafelkow z >1% (oczekiwane ok. 0%, bo to tereny bez zabudowy)")

    najgorsze = sorted(najgorsze)[:6]
    if najgorsze:
        fig, osie = plt.subplots(len(najgorsze), 3, figsize=(9, 3 * len(najgorsze)))
        osie = np.atleast_2d(osie)
        for r, (iou, m, ix, j) in enumerate(najgorsze):
            nmt, maska, pred = dane[m]
            osie[r, 0].imshow(nmt[j], cmap="terrain"); osie[r, 0].set_title(f"{m} #{ix}  IoU {iou:.2f}", fontsize=9)
            osie[r, 1].imshow(maska[j], cmap="gray"); osie[r, 1].set_title("maska urzedowa", fontsize=9)
            osie[r, 2].imshow(pred[j], cmap="gray"); osie[r, 2].set_title("predykcja", fontsize=9)
            for a in osie[r]:
                a.axis("off")
        plt.tight_layout(); plt.savefig("diagnoza_modelu.png", dpi=110)
        print("\n4) Zapisano diagnoza_modelu.png (najgorsze kafelki z probki).")


if __name__ == "__main__":
    main()
