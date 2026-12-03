"""
Wyniki do sekcji 4.3 pracy: symulacja zalania dla kilku miast.

Uruchom w folderze aplikacji (tam gdzie flood_engine.py, animacja_miasto.py, ui_common.py, best_model.pth):
    python wyniki_symulacji.py
    python wyniki_symulacji.py --miasta poznan wroclaw warszawa --crop-km 1.0 --max-rise 4

Dla kazdego miasta:
  1. wybiera kadr z rzeka (auto_center, jak w aplikacji) albo bierze srodek z --srodek,
  2. wykrywa budynki modelem (best_model.pth) - i, dla porownania, bierze maske BDOT10k,
  3. szacuje grunt z NMPT, wyznacza poziom rzeki i zalewa co 10 cm wzrostu (flood-fill od rzeki),
  4. liczy % zalanego terenu, % zalanych budynkow i budynki w klasach <0,5 / 0,5-1,5 / >=1,5 m.

Zapisuje do folderu wyniki_4_3/:
  krzywa_<miasto>_<maska>.csv, klasy_<miasto>_<maska>.csv   (dane)
  klatki_<miasto>.png                                       (rysunek: klatki animacji)
  wykres_zalanie.png                                        (% terenu i % budynkow vs wzrost)
  wykres_klasy.png                                          (zalane budynki wg klas glebokosci)
  podsumowanie.txt                                          (to wklej mi do czatu)

Nie zmienia zadnych plikow aplikacji.
"""
import argparse
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

def _znajdz_modul(nazwa="flood_engine.py"):
    """Skrypt dziala z dowolnego miejsca repo: szuka flood_engine.py obok siebie, w podfolderach i folderze wyzej."""
    baza = os.path.dirname(os.path.abspath(__file__))
    for start in (baza, os.getcwd(), os.path.dirname(baza)):
        for root, dirs, files in os.walk(start):
            dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "venv", ".venv", "node_modules")]
            if nazwa in files:
                return root
            if root[len(start):].count(os.sep) >= 3:
                dirs[:] = []
    return None


_folder_app = _znajdz_modul()
if _folder_app is None:
    sys.exit("Nie znalazlem flood_engine.py. Wrzuc wyniki_symulacji.py do folderu z flood_engine.py "
             "albo uruchom go z folderu repozytorium.")
sys.path.insert(0, _folder_app)
import animacja_miasto as am
import flood_engine as fe

# Pliki wejsciowe (zmien, jesli nazywaja sie inaczej). maska = BDOT10k (tylko do porownania).
MIASTA = {
    "poznan":    {"nmpt": "NMPT_POZNAN_CALOSC.tif",    "maska": "idealna_maska_budynkow.tif",            "nazwa": "Poznań"},
    "bydgoszcz": {"nmpt": "NMPT_BYDGOSZCZ_CALOSC.tif", "maska": "idealna_maska_budynkow_bydgoszcz.tif",  "nazwa": "Bydgoszcz"},
    "wroclaw":   {"nmpt": "NMPT_WROCLAW_CALOSC.tif",   "maska": "WROCLAW_maska_budynkow.tif",            "nazwa": "Wrocław"},
    "warszawa":  {"nmpt": "NMPT_WARSZAWA_CALOSC.tif",  "maska": "WARSZAWA_maska_budynkow.tif",           "nazwa": "Warszawa"},
}
KLASY = ["<0.5 m", "0.5–1.5 m", "≥1.5 m"]


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--miasta", nargs="+", default=["poznan", "wroclaw", "warszawa"], choices=list(MIASTA))
    p.add_argument("--crop-km", type=float, default=1.0, help="bok kadru [km]")
    p.add_argument("--max-rise", type=float, default=4.0, help="maks. wzrost poziomu wody [m]")
    p.add_argument("--step", type=float, default=0.1, help="krok wzrostu [m]")
    p.add_argument("--out", default="wyniki_4_3")
    p.add_argument("--bez-modelu", action="store_true", help="tylko maska BDOT10k (bez torch)")
    p.add_argument("--srodek", nargs=3, action="append", metavar=("MIASTO", "X", "Y"),
                   help="reczny srodek kadru w ukladzie pliku (EPSG:2180), np. --srodek poznan 358000 506000")
    p.add_argument("--poziom", nargs=2, action="append", metavar=("MIASTO", "M_NPM"),
                   help="reczny poziom wody w stanie poczatkowym [m n.p.m.], np. --poziom poznan 51.7 "
                        "(gdy automat ustawi poziom rzeki za wysoko i woda stoi od poczatku w calym miescie)")
    p.add_argument("--nmt", nargs=2, action="append", metavar=("MIASTO", "PLIK"),
                   help="oficjalny NMT jako grunt (jak w aplikacji), np. --nmt poznan NMT_POZNAN.tif")
    p.add_argument("--skan", metavar="MIASTO", choices=list(MIASTA),
                   help="przeszukaj okolice i wypisz kadry z zabudowa, ktore sie nadaja na pokaz (tylko maska BDOT10k, bez modelu)")
    p.add_argument("--wody", metavar="MIASTO", choices=list(MIASTA),
                   help="wypisz poziomy plaskich powierzchni (wody) w kadrze i zapisz ich mape; do wyboru --poziom")
    p.add_argument("--zasieg-km", type=float, default=2.0, help="skan: jak daleko od srodka szukac [km]")
    p.add_argument("--krok-m", type=float, default=500.0, help="skan: odstep miedzy srodkami kadrow [m]")
    return p.parse_args()


def wybierz_kadr(nmpt, crop_km, reczny=None):
    info, errors, _ = fe.inspect_tif(nmpt)
    if errors:
        raise ValueError(errors[0])
    if reczny:
        cx, cy = reczny
    else:
        ov, (sx, sy) = fe.read_overview(nmpt, max_px=900)
        win_ov = crop_km * 1000 / (sx * info["res"][0])
        ix, iy = fe.auto_center(ov, win_ov)
        x0, y0 = info["bounds"][0], info["bounds"][3]
        cx = x0 + ix * sx * info["res"][0]
        cy = y0 - iy * sy * info["res"][1]
    # make_window oczekuje srodka w pikselach zrodla
    cx_src = (cx - info["bounds"][0]) / info["res"][0]
    cy_src = (info["bounds"][3] - cy) / info["res"][1]
    window = fe.make_window(info, cx_src, cy_src, crop_km * 1000)
    terrain, bounds = fe.read_terrain_crop(nmpt, window, info)
    return terrain, bounds, (cx, cy)


def symuluj(terrain, mask, rises, base_override=None, ground_in=None, keep=()):
    """Zwraca (wiersze krzywej, wiersze klas, dane do klatek). Woda liczona na gruncie jak w aplikacji."""
    ground = ground_in if ground_in is not None else am.estimate_ground(terrain, mask)
    surface = am.estimate_river_surface(ground)
    auto_base = surface + am.RIVER_MARGIN_M     # poziom wody w stanie poczatkowym (rise = 0), z automatu
    base = float(base_override) if base_override is not None else auto_base
    seed = am.build_river_seed(ground, base, base + 1.0)
    bi = am.precompute_buildings(mask > 0.5)
    n_bld = int(bi["valid"].sum())
    base_flood = am.compute_flood_mask(ground, base, seed)

    krzywa, klasy, klatki = [], [], {}
    for r in rises:
        wl = base + r
        fl = am.compute_flood_mask(ground, wl, seed)
        depth = np.where(fl, np.maximum(wl - ground, 0.0), 0.0).astype(np.float32)
        if fl.any():
            fb, md = am.flooded_buildings(bi, fl, depth)
        else:   # am.flooded_buildings wywala sie (bincount z pustej tablicy daje int), gdy nic nie jest zalane
            fb, md = np.zeros(bi["n"] + 1, bool), np.zeros(bi["n"] + 1)
        k1 = int((fb & (md < 0.5)).sum())
        k2 = int((fb & (md >= 0.5) & (md < 1.5)).sum())
        k3 = int((fb & (md >= 1.5)).sum())
        n_fl = int(fb.sum())
        krzywa.append({"rise_m": round(float(r), 2),
                       "area_pct": 100 * float(fl.mean()),
                       "area_pct_bez_koryta": 100 * float((fl & ~base_flood).mean()),
                       "bld_pct": 100 * n_fl / max(n_bld, 1), "bld_n": n_fl})
        klasy.append({"rise_m": round(float(r), 2), "plytko": k1, "srednio": k2, "gleboko": k3})
        if round(float(r), 2) in keep:      # przechowujemy tylko klatki do rysunku (oszczednosc RAM przy duzych kadrach)
            klatki[round(float(r), 2)] = (fl, fb, md, bi["lab"])
    meta = {"surface": surface, "base": base, "auto_base": auto_base, "p05": float(np.percentile(ground, 0.5)),
            "reczny": base_override is not None, "n_bld": n_bld, "river_frac": float((ground < base).mean()),
            "ground": ground, "t_min": float(ground.min()), "t_max": float(ground.max()),
            "bld_pct": 100 * float((mask > 0.5).mean())}
    return krzywa, klasy, klatki, meta


def wody(m, a, reczne):
    """Diagnostyka: wypisuje poziomy plaskich powierzchni (woda) w kadrze, zeby wybrac --poziom z danych, nie z automatu."""
    from scipy.ndimage import uniform_filter, label
    cfg = MIASTA[m]
    terrain, bounds, centrum = wybierz_kadr(cfg["nmpt"], a.crop_km, reczne.get(m))
    t = terrain.astype(np.float64)
    ok = np.isfinite(t)
    t0 = np.where(ok, t, 0.0)
    mu = uniform_filter(t0, 9)
    sd = np.sqrt(np.maximum(uniform_filter(t0 * t0, 9) - mu * mu, 0))
    plaskie = ok & (sd < 0.03)                       # plaska = odchylenie < 3 cm w oknie 9x9 px (4,5 m)
    lab, n = label(plaskie)
    pole = np.bincount(lab.ravel())[1:] if n else np.array([])
    print(f"\n=== {cfg['nazwa']}: kadr {a.crop_km:g} km, srodek X={centrum[0]:.0f} Y={centrum[1]:.0f} ===")
    print("Plaskie powierzchnie >= 0,3% kadru (kandydaci na wode), od najwiekszej:")
    print("  poziom[m n.p.m.]  pole[%]   polozenie w kadrze (kolumna%, wiersz%)")
    h, w = t.shape
    wiersze = []
    for i in np.argsort(-pole):
        if 100 * pole[i] / t.size < 0.3 or len(wiersze) >= 12:
            break
        mm = lab == (i + 1)
        yy, xx = np.nonzero(mm)
        wiersze.append((float(np.median(t[mm])), 100 * pole[i] / t.size, 100 * xx.mean() / w, 100 * yy.mean() / h))
    for z, p, cx, cy in wiersze:
        print(f"  {z:14.2f}  {p:7.1f}   ({cx:4.0f}%, {cy:4.0f}%)")
    out = os.path.join(a.out, f"wody_{m}.png")
    os.makedirs(a.out, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(np.where(ok, t, np.nan), cmap="gray")
    pokaz = np.where(plaskie & (np.bincount(lab.ravel(), minlength=n + 1)[lab] >= 0.003 * t.size), t, np.nan)
    im = ax.imshow(pokaz, cmap="turbo")
    fig.colorbar(im, ax=ax, shrink=0.7, label="flat surface elevation [m a.s.l.]")
    ax.axis("off")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("Mapa:", out)


def skan(m, a, reczne, poziomy):
    """Sprawdza siatke kadrow wokol srodka i wypisuje te, w ktorych woda zalewa budynki w sensownym tempie."""
    cfg = MIASTA[m]
    if not os.path.exists(cfg["maska"]):
        sys.exit(f"Skan potrzebuje maski BDOT10k: brak {cfg['maska']}")
    _, _, (cx0, cy0) = wybierz_kadr(cfg["nmpt"], a.crop_km, reczne.get(m))
    n = int(a.zasieg_km * 1000 // a.krok_m)
    rises = np.array([0.0, 2.0, 4.0, 6.0, 8.0])
    wiersze = []
    print(f"Skan {cfg['nazwa']}: srodek {cx0:.0f}, {cy0:.0f}; siatka {2 * n + 1}x{2 * n + 1}, krok {a.krok_m:g} m")
    for iy in range(-n, n + 1):
        for ix in range(-n, n + 1):
            cx, cy = cx0 + ix * a.krok_m, cy0 + iy * a.krok_m
            try:
                terrain, bounds, _ = wybierz_kadr(cfg["nmpt"], a.crop_km, (cx, cy))
                mask = fe.read_mask_crop(cfg["maska"], bounds, terrain.shape)
                if mask.mean() < 0.015:
                    continue
                kr, _, _, meta = symuluj(terrain, mask, rises, poziomy.get(m))
            except Exception as exc:
                print(f"  ({cx:.0f},{cy:.0f}) pominiety: {exc}")
                continue
            koryto = 100 * meta["river_frac"]
            if koryto < 0.5 or meta["n_bld"] < 60:
                continue
            b = [k["bld_pct"] for k in kr]
            wiersze.append((b[3] - b[0], cx, cy, meta["n_bld"], koryto, b, meta["base"], meta["p05"]))
            print(f"  ({cx:.0f},{cy:.0f}) bud={meta['n_bld']:>4} koryto={koryto:4.1f}% zalane% +0/+2/+4/+6/+8: "
                  + " / ".join(f"{x:4.1f}" for x in b) + f"  poziom={meta['base']:.2f}")
    # dobry pokaz: malo budynkow zalanych na starcie, wyrazny przyrost do +2 m, duzo budynkow
    ok = [w for w in wiersze if w[5][0] < 15]
    ok.sort(key=lambda w: -(w[0] + 0.02 * w[3]))
    print("\n=== NAJLEPSZE KANDYDACI (zalane <15% na starcie, najwiekszy przyrost do +6 m) ===")
    out = []
    for w in ok[:8]:
        linia = (f"--srodek {m} {w[1]:.0f} {w[2]:.0f}   budynkow {w[3]}, koryto {w[4]:.1f}%, zalane% +0/+2/+4/+6/+8: "
                 + " / ".join(f"{x:.1f}" for x in w[5]) + f", poziom wody {w[6]:.2f} m n.p.m.")
        print("  " + linia)
        out.append(linia)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"skan_{m}.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    if not out:
        print("  Nic nie spelnia warunkow. Zwieksz --zasieg-km albo sprawdz --poziom.")


def zapisz_csv(path, wiersze):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(wiersze[0].keys()))
        w.writeheader()
        for r in wiersze:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})


def rysuj_klatki(path, nazwa, terrain, mask, klatki, meta, rises_pokaz):
    n = len(rises_pokaz)
    fig, axs = plt.subplots(1, n, figsize=(3.6 * n, 3.9))
    axs = np.atleast_1d(axs)
    lo, hi = np.percentile(terrain, (1, 99))
    cm_bld = ListedColormap(["#00000000", "#FFD600", "#FF9800", "#D50000", "#6d6d6d"])
    for ax, r in zip(axs, rises_pokaz):
        fl, fb, md, lab = klatki[round(float(r), 2)]
        ax.imshow(terrain, cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear")
        w = np.zeros((*terrain.shape, 4), np.float32)
        w[fl] = (0.04, 0.38, 0.95, 0.65)
        ax.imshow(w, interpolation="nearest")
        cls = np.zeros(lab.max() + 1, np.uint8)
        cls[:] = 4                                   # budynek niezalany (szary)
        cls[0] = 0
        cls[fb & (md < 0.5)] = 1
        cls[fb & (md >= 0.5) & (md < 1.5)] = 2
        cls[fb & (md >= 1.5)] = 3
        # etykiety poza 'valid' (male obiekty) tez szare
        ax.imshow(cls[lab], cmap=cm_bld, vmin=0, vmax=4, interpolation="nearest")
        ax.set_title(f"+{r:g} m", fontsize=11)
        ax.axis("off")
    fig.tight_layout()   # bez tytulu: opis kolorow jest w podpisie rysunku w artykule
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    a = parse()
    reczne = {m: (float(x), float(y)) for m, x, y in (a.srodek or [])}
    poziomy = {m: float(v) for m, v in (a.poziom or [])}
    nmty = {m: f for m, f in (a.nmt or [])}
    if a.wody:
        return wody(a.wody, a, reczne)
    if a.skan:
        return skan(a.skan, a, reczne, poziomy)
    os.makedirs(a.out, exist_ok=True)
    rises = np.round(np.arange(0.0, a.max_rise + 1e-9, a.step), 2)
    pokaz = [r for r in ((0, 1, 2, 3, 4) if a.max_rise <= 4 else (0, 2, 4, 6, 8)) if r <= a.max_rise]

    pred = None
    if not a.bez_modelu:
        # to samo co ui_common.zaladuj_model / funkcja_predykcji, ale bez importu streamlit
        import torch
        import segmentation_models_pytorch as smp
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = smp.Unet(encoder_name="resnet34", in_channels=1, classes=1).to(device)
        ckpt = torch.load("best_model.pth", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
        model.eval()

        def pred(arr):
            h, w = arr.shape
            ph, pw = (-h) % 32, (-w) % 32
            x = np.pad(arr, ((0, ph), (0, pw)), mode="reflect")
            t = torch.from_numpy(x.astype(np.float32))[None, None].to(device)
            with torch.no_grad():
                p = torch.sigmoid(model(t))[0, 0].cpu().numpy()
            return p[:h, :w]

    wyniki = {}
    log = []
    for m in a.miasta:
        cfg = MIASTA[m]
        print(f"\n=== {cfg['nazwa']} ===")
        terrain, bounds, centrum = wybierz_kadr(cfg["nmpt"], a.crop_km, reczne.get(m))
        print(f"Kadr {terrain.shape[1]}x{terrain.shape[0]} px, srodek (EPSG:2180): {centrum[0]:.0f}, {centrum[1]:.0f}")
        log.append(f"\n##### {cfg['nazwa']}: kadr {a.crop_km:g} km, srodek X={centrum[0]:.0f} Y={centrum[1]:.0f}")
        maski = {}
        if os.path.exists(cfg["maska"]):
            maski["BDOT10k"] = fe.read_mask_crop(cfg["maska"], bounds, terrain.shape)
        else:
            print(f"  (brak {cfg['maska']}, pomijam maske BDOT10k)")
        if pred is not None:
            maski["model"] = fe.predict_mask(terrain, pred)
        for nazwa_m, mask in maski.items():
            base_o = poziomy.get(m)
            ground_in = None
            if m in nmty:
                nmt_crop, cover = fe.read_ground_crop(nmty[m], bounds, terrain.shape)
                ground_in = fe.prepare_ground(terrain, nmt_crop, cover)
            krzywa, klasy, klatki, meta = symuluj(terrain, mask, rises, base_o, ground_in,
                                                  keep={round(float(x), 2) for x in pokaz})
            if meta["auto_base"] - meta["p05"] > 3.0 and not meta["reczny"]:
                ostrz = (f"UWAGA: automatyczny poziom wody {meta['auto_base']:.2f} m n.p.m. leży {meta['auto_base'] - meta['p05']:.1f} m "
                         f"nad najnizszym terenem kadru ({meta['p05']:.2f} m). Rzeka moze byc zle wykryta "
                         f"(woda stoi od poczatku w calym kadrze). Podaj --poziom {m} <m n.p.m.>.")
                print("  " + ostrz)
                log.append(ostrz)
            zapisz_csv(os.path.join(a.out, f"krzywa_{m}_{nazwa_m}.csv"), krzywa)
            zapisz_csv(os.path.join(a.out, f"klasy_{m}_{nazwa_m}.csv"), klasy)
            wyniki[(m, nazwa_m)] = (krzywa, klasy)
            log.append(f"\n[{nazwa_m}] budynki: {meta['n_bld']} (>= {am.MIN_BLD_PX} px), "
                       f"zabudowa {meta['bld_pct']:.1f}% kadru, poziom rzeki {meta['base']:.2f} m n.p.m., "
                       f"teren {meta['t_min']:.1f}-{meta['t_max']:.1f} m n.p.m., "
                       f"koryto {100 * meta['river_frac']:.1f}% kadru")
            log.append("wzrost[m]  teren%  teren_bez_koryta%  budynki%  budynki_n  <0,5  0,5-1,5  >=1,5")
            for k, c in zip(krzywa, klasy):
                if abs(k["rise_m"] * 2 - round(k["rise_m"] * 2)) < 1e-6:   # co 0,5 m
                    log.append(f"{k['rise_m']:>8.1f} {k['area_pct']:>8.1f} {k['area_pct_bez_koryta']:>12.1f} "
                               f"{k['bld_pct']:>11.1f} {k['bld_n']:>9d} {c['plytko']:>6d} {c['srednio']:>7d} {c['gleboko']:>7d}")
            if nazwa_m == ("model" if pred is not None else "BDOT10k"):
                rysuj_klatki(os.path.join(a.out, f"klatki_{m}.png"), cfg["nazwa"], terrain, mask,
                             klatki, meta, pokaz)
            del klatki

    # wykres: % terenu i % budynkow vs wzrost (maska glowna: model, a bez modelu BDOT10k)
    glowna = "model" if pred is not None else "BDOT10k"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    for m in a.miasta:
        if (m, glowna) in wyniki:
            k = wyniki[(m, glowna)][0]
            x = [r["rise_m"] for r in k]
            a1.plot(x, [r["area_pct_bez_koryta"] for r in k], label=MIASTA[m]["nazwa"])
            a2.plot(x, [r["bld_pct"] for r in k], label=MIASTA[m]["nazwa"])
    a1.set_title("Flooded area (excluding river channel)")
    a2.set_title("Flooded buildings")
    for ax in (a1, a2):
        ax.set_xlabel("Water level rise above initial state [m]")
        ax.set_ylabel("%")
        ax.grid(alpha=.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "wykres_zalanie.png"), dpi=200)
    plt.close(fig)

    # wykres: klasy glebokosci (skumulowane) dla kazdego miasta
    fig, axs = plt.subplots(1, len(a.miasta), figsize=(4 * len(a.miasta), 3.8), sharey=False)
    axs = np.atleast_1d(axs)
    for ax, m in zip(axs, a.miasta):
        if (m, glowna) not in wyniki:
            continue
        c = wyniki[(m, glowna)][1]
        x = [r["rise_m"] for r in c]
        ax.stackplot(x, [r["plytko"] for r in c], [r["srednio"] for r in c], [r["gleboko"] for r in c],
                     labels=KLASY, colors=["#FFD600", "#FF9800", "#D50000"])
        ax.set_title(MIASTA[m]["nazwa"])
        ax.set_xlabel("Water level rise [m]")
        ax.set_ylabel("Number of flooded buildings")
    axs[0].legend(title="Water depth at walls", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "wykres_klasy.png"), dpi=200)
    plt.close(fig)

    with open(os.path.join(a.out, "podsumowanie.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log))
    print("\n".join(log))
    print(f"\nGotowe. Wyniki w folderze: {a.out}/")


if __name__ == "__main__":
    main()