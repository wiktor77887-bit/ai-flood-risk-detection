"""
baseline_ndsm.py - metoda odniesienia (baseline) dla segmentacji budynkow: progowanie nDSM.
Odpowiedz na uwage recenzenta "brak porownania z innymi metodami".

Dla Warszawy (walidacja) i Krakowa (test), na DOKLADNIE tych samych kafelkach co tabela 1:
  1. pobiera oficjalny NMT dla kadru NMPT_<MIASTO>_CALOSC.tif: najpierw arkusze .asc ze skorowidza
     Geoportalu (jak krakow_test.py, folder NMT_PLIKI_<MIASTO>/), a gdy to sie nie uda - z usługi WCS
     w blokach 1 x 1 km (cache_nmt_<miasto>/). Mozna przerwac i uruchomic ponownie,
  2. liczy nDSM = NMPT - NMT (wysokosc obiektow nad gruntem),
  3. dwa warianty baseline'u:
       A: budynek = nDSM > prog, bez obiektow < 30 px
       B: jak A, ale bez obiektow o chropowatym wnetrzu (korony drzew; miara chropowatosci z sekcji 3.3)
     Progi wybieramy na Warszawie (walidacja) i stosujemy bez zmian w Krakowie (test),
  4. na tych samych kafelkach liczy tez U-Net (best_model.pth) - wyniki obok siebie,
  5. zapisuje baseline_wynik.txt.

UZYCIE (w folderze projektu):  python baseline_ndsm.py
Wymaga: rasterio, numpy, scipy, requests, torch, segmentation_models_pytorch.
Potrzebne pliki: NMPT_WARSZAWA_CALOSC.tif, WARSZAWA_maska_budynkow.tif, patches_warszawa_*.npy,
                 NMPT_KRAKOW_CALOSC.tif, KRAKOW_maska_budynkow.tif, patches_krakow_*.npy, best_model.pth
"""
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from scipy import ndimage as ndi

NMT_URL = "https://mapy.geoportal.gov.pl/wss/service/PZGIK/NMT/GRID1/WCS/DigitalTerrainModel"
NMT_COVERAGE = "DTM_PL-EVRF2007-NH"
MIASTA = [  # (nazwa, NMPT, maska, prefiks kafelkow, rola)
    ("warszawa", "NMPT_WARSZAWA_CALOSC.tif", "WARSZAWA_maska_budynkow.tif", "patches_warszawa", "walidacja"),
    ("krakow", "NMPT_KRAKOW_CALOSC.tif", "KRAKOW_maska_budynkow.tif", "patches_krakow", "test"),
]
PATCH = 256
BLOK_M = 1000.0                 # bok bloku pobieranego z WCS [m]
PROGI = [2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]
PROGI_R = [0.2, 0.35, 0.5, 0.75, 1.0, 1.5]   # prog chropowatosci wnetrza obiektu [m] (wariant B)
MIN_OBIEKT = 30                 # px, jak w symulacji
WORKERS = 4


# ------------------------------------------------------------------ pobieranie NMT
def _aaigrid(text):
    tok = text.split()
    head, i = {}, 0
    while i + 1 < len(tok) and tok[i].lower() in ("ncols", "nrows", "xllcorner", "yllcorner", "xllcenter",
                                                  "yllcenter", "cellsize", "dx", "dy", "nodata_value"):
        head[tok[i].lower()] = tok[i + 1]
        i += 2
    nr, nc = int(head["nrows"]), int(head["ncols"])
    a = np.array(tok[i:i + nr * nc], dtype=np.float32).reshape(nr, nc)
    a[a == float(head.get("nodata_value", -9999))] = np.nan
    return a


def _blok(e0, n0, px, proby=5):
    """Blok NMT o lewym-dolnym rogu (e0, n0), bok BLOK_M, rozmiar px x px."""
    params = {"SERVICE": "WCS", "VERSION": "1.0.0", "REQUEST": "GetCoverage", "COVERAGE": NMT_COVERAGE,
              "FORMAT": "image/x-aaigrid", "CRS": "EPSG:2180", "RESPONSE_CRS": "EPSG:2180",
              "BBOX": f"{e0:.3f},{n0:.3f},{e0 + BLOK_M:.3f},{n0 + BLOK_M:.3f}", "WIDTH": px, "HEIGHT": px}
    last = None
    for p in range(proby):
        try:
            r = requests.get(NMT_URL, params=params, timeout=600)
            if r.status_code == 429:
                time.sleep(min(120, float(r.headers.get("Retry-After", 10 * (p + 1)))))
                continue
            r.raise_for_status()
            if r.content[:1] == b"<":
                raise RuntimeError(r.text[:200].replace("\n", " "))
            return _aaigrid(r.text)
        except Exception as e:
            last = e
            time.sleep(3 * (p + 1))
    raise RuntimeError(f"WCS NMT nie zwrocil bloku ({e0}, {n0}): {last}")


def pobierz_nmt(miasto, transform, shape):
    """NMT na siatce NMPT (ta sama transformacja i rozmiar)."""
    cache = Path(f"cache_nmt_{miasto}")
    cache.mkdir(exist_ok=True)
    x0, y1 = transform.c, transform.f                    # lewy-gorny naroznik NMPT
    res = transform.a
    H, W = shape
    bpx = int(round(BLOK_M / res))
    ny, nx = int(np.ceil(H / bpx)), int(np.ceil(W / bpx))
    jobs = [(i, j) for i in range(ny) for j in range(nx)]

    def zadanie(ij):
        i, j = ij
        f = cache / f"nmt_{i}_{j}.npy"
        if f.exists():
            return ij, np.load(f)
        e0, n0 = x0 + j * BLOK_M, y1 - (i + 1) * BLOK_M
        try:
            a = _blok(e0, n0, bpx)                       # 0,5 m wprost z serwera
        except Exception:
            a = _blok(e0, n0, bpx // 2)                  # zapas: 1 m i przeskalowanie
        if a.shape != (bpx, bpx):
            a = ndi.zoom(np.nan_to_num(a, nan=np.nanmedian(a)), (bpx / a.shape[0], bpx / a.shape[1]), order=1)
        np.save(f, a.astype(np.float32))
        return ij, a

    nmt = np.full((ny * bpx, nx * bpx), np.nan, np.float32)
    t0, gotowe = time.time(), 0
    with ThreadPoolExecutor(WORKERS) as ex:
        for (i, j), a in ex.map(zadanie, jobs):
            nmt[i * bpx:(i + 1) * bpx, j * bpx:(j + 1) * bpx] = a
            gotowe += 1
            print(f"   NMT {miasto}: blok {gotowe}/{len(jobs)} ({time.time() - t0:.0f} s)", end="\r")
    print()
    return nmt[:H, :W]


# ------------------------------------------------------------------ NMT z arkuszy (skorowidz, jak krakow_test.py)
WMS_NMT = "https://mapy.geoportal.gov.pl/wss/service/PZGIK/NMT/WMS/"
USLUGI_NMT = ["SkorowidzeUkladEVRF2007", "SkorowidzeWgAktualnosci"]


def _wms(usluga, params):
    r = requests.get(WMS_NMT + usluga, params=params, timeout=90, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    return r.text


def nmt_z_arkuszy(miasto, bounds, shape):
    """Arkusze NMT ze skorowidza, sklejone na siatke NMPT (bounds, 0,5 m). None, gdy sie nie uda."""
    import html
    import re
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.merge import merge
    folder = Path(f"NMT_PLIKI_{miasto.upper()}")
    folder.mkdir(exist_ok=True)
    lista = folder / "lista_arkuszy.txt"
    if lista.exists():
        urls = [l.split("\t")[0] for l in lista.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        usluga, warstwy = None, []
        for u in USLUGI_NMT:
            try:
                cap = _wms(u, {"SERVICE": "WMS", "REQUEST": "GetCapabilities"})
            except Exception as e:
                print(f"   skorowidz NMT {u} niedostepny: {e}")
                continue
            w = [(int(m.group(1)), n) for n in dict.fromkeys(re.findall(r"<Name>([^<]+)</Name>", cap))
                 for m in [re.search(r"NMT\D*(\d{4})", n)] if m]
            if w:
                usluga, warstwy = u, [n for _, n in sorted(w, reverse=True)]
                break
        if not usluga:
            return None
        print(f"   skorowidz NMT: {usluga}, warstwy: {', '.join(warstwy)}")
        xs = np.arange(bounds[0] + 300, bounds[2], 600)
        ys = np.arange(bounds[1] + 300, bounds[3], 600)
        znalezione = {}
        for i, (x, y) in enumerate((x, y) for y in ys for x in xs):
            for w in warstwy:
                try:
                    t = html.unescape(_wms(usluga, {
                        "SERVICE": "WMS", "VERSION": "1.1.1", "REQUEST": "GetFeatureInfo", "LAYERS": w,
                        "QUERY_LAYERS": w, "STYLES": "", "SRS": "EPSG:2180", "BBOX": f"{x - 50},{y - 50},{x + 50},{y + 50}",
                        "WIDTH": 101, "HEIGHT": 101, "X": 50, "Y": 50, "FEATURE_COUNT": 20,
                        "FORMAT": "image/png", "INFO_FORMAT": "text/html"}))
                except Exception:
                    continue
                u = re.findall(r"https?://opendata\.geoportal\.gov\.pl/NumDaneWys/NMT/[^\"'<>\s]+?\.(?:asc|tif)", t)
                if u:
                    for a in u:
                        znalezione.setdefault(a, w)
                    break
            print(f"   punkt {i + 1}/{len(xs) * len(ys)}, arkuszy NMT: {len(znalezione)}", end="\r")
        print()
        if not znalezione:
            return None
        kolej = {w: i for i, w in enumerate(warstwy)}
        urls = sorted(znalezione, key=lambda a: kolej.get(znalezione[a], 99))
        lista.write_text("\n".join(f"{a}\t{znalezione[a]}" for a in urls) + "\n", encoding="utf-8")
    for i, a in enumerate(urls, 1):
        cel = folder / a.rsplit("/", 1)[1]
        if not cel.exists():
            print(f"   pobieram arkusz NMT {i}/{len(urls)} {cel.name}", end="\r")
            r = requests.get(a, timeout=600, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            cel.write_bytes(r.content)
    print()
    src = [rasterio.open(folder / a.rsplit("/", 1)[1]) for a in urls]
    try:
        arr, _ = merge(src, bounds=bounds, res=0.5, nodata=-9999.0, method="first", resampling=Resampling.bilinear)
    except TypeError:                                    # starsze rasterio bez parametru resampling
        arr, _ = merge(src, bounds=bounds, res=0.5, nodata=-9999.0, method="first")
    for s_ in src:
        s_.close()
    arr = arr[0, :shape[0], :shape[1]].astype(np.float32)
    arr[arr <= -9000] = np.nan
    return arr


# ------------------------------------------------------------------ te same kafelki co precompute.py
def kafelki(nmpt, maska):
    """Indeksy (py, px) kafelkow w kolejnosci z patches_<miasto>_*.npy - kopia logiki precompute.py."""
    nmt = nmpt.copy()
    nmt[nmt < -100] = np.nan
    nmt = np.nan_to_num(nmt, nan=float(np.nanmean(nmt)))
    m = maska.astype(np.float32).copy()
    m[m == 255] = 0
    h, w = min(nmt.shape[0], m.shape[0]), min(nmt.shape[1], m.shape[1])
    nmt, m = nmt[:h, :w], m[:h, :w]
    ph, pw = (PATCH - h % PATCH) % PATCH, (PATCH - w % PATCH) % PATCH
    nmt = np.pad(nmt, ((0, ph), (0, pw)), mode="reflect")
    m = np.pad(m, ((0, ph), (0, pw)), mode="constant")
    p2, p98 = np.percentile(nmt, 2), np.percentile(nmt, 98)
    norm = np.clip((nmt - p2) / (p98 - p2 + 1e-6), 0, 1)
    gy, gx = nmt.shape[0] // PATCH, nmt.shape[1] // PATCH
    wazne, sumy = [], []
    for py in range(gy):
        for px in range(gx):
            sl = (slice(py * PATCH, (py + 1) * PATCH), slice(px * PATCH, (px + 1) * PATCH))
            if norm[sl].std() < 0.01 or m[sl].sum() < 200:
                continue
            wazne.append((py, px))
            sumy.append(m[sl].sum())
    kol = np.argsort(np.array(sumy, dtype=np.float32))[::-1]
    return [wazne[k] for k in kol], nmt, m, (h, w)


def metryki(tp, fp, fn):
    T, F, N = tp.sum(), fp.sum(), fn.sum()
    return T / (T + F + N), 2 * T / (2 * T + F + N), T / (T + F), T / (T + N)


def licz(pred_fn, idx, m):
    n = len(idx)
    tp, fp, fn = np.zeros(n), np.zeros(n), np.zeros(n)
    for k, (py, px) in enumerate(idx):
        sl = (slice(py * PATCH, (py + 1) * PATCH), slice(px * PATCH, (px + 1) * PATCH))
        p, g = pred_fn(k, sl), m[sl] > 0.5
        tp[k], fp[k], fn[k] = (p & g).sum(), (p & ~g).sum(), (~p & g).sum()
    return tp, fp, fn


def wiersz(nazwa, tp, fp, fn):
    n, t = len(tp), len(tp) // 3
    a = metryki(tp, fp, fn)
    d = metryki(tp[:t], fp[:t], fn[:t])[0]
    z = metryki(tp[n - t:], fp[n - t:], fn[n - t:])[0]
    return (f"  {nazwa:32s} IoU {100 * a[0]:5.1f} | Dice {100 * a[1]:5.1f} | precyzja {100 * a[2]:5.1f} | "
            f"czulosc {100 * a[3]:5.1f} | IoU duzo {100 * d:5.1f} | IoU malo {100 * z:5.1f}")


def bez_malych(b):
    lab, n = ndi.label(b)
    if n == 0:
        return b
    rozm = np.bincount(lab.ravel())
    return (rozm >= MIN_OBIEKT)[lab] & b


# ------------------------------------------------------------------ main
def main():
    import rasterio
    import torch
    import segmentation_models_pytorch as smp

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load("best_model.pth", map_location=dev, weights_only=False)
    model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=1, classes=1).to(dev)
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    model.eval()

    out, prog_a, prog_b = [], None, None
    for miasto, f_nmpt, f_maska, prefix, rola in MIASTA:
        print(f"\n===== {miasto} ({rola}) =====")
        with rasterio.open(f_nmpt) as s:
            nmpt, tr = s.read(1).astype(np.float32), s.transform
        with rasterio.open(f_maska) as s:
            maska = s.read(1)
        idx, nmpt_c, m, (h, w) = kafelki(nmpt, maska)
        del nmpt
        # kontrola: te same kafelki co w patches_<miasto>_mask.npy
        ref = np.load(f"{prefix}_mask.npy", mmap_mode="r")
        if len(ref) != len(idx):
            raise SystemExit(f"Liczba kafelkow {len(idx)} != {len(ref)} w {prefix}_mask.npy - inne dane wejsciowe?")
        zgodne = sum(np.array_equal(np.asarray(ref[k]), m[py * PATCH:(py + 1) * PATCH, px * PATCH:(px + 1) * PATCH])
                     for k, (py, px) in enumerate(idx[:200]))
        print(f"   {len(idx)} kafelkow; zgodnosc z {prefix}_mask.npy na pierwszych 200: {zgodne}/200")

        print("1) Oficjalny NMT (arkusze ze skorowidza, w razie problemow WCS)...")
        bounds = (tr.c, tr.f + tr.e * h, tr.c + tr.a * w, tr.f)
        try:
            nmt = nmt_z_arkuszy(miasto, bounds, (h, w))
        except Exception as e:
            print(f"   arkusze NMT nie zadzialaly ({e}), przechodze na WCS")
            nmt = None
        if nmt is None or nmt.shape != (h, w):
            nmt = pobierz_nmt(miasto, tr, (h, w))
        nmt = np.pad(nmt, ((0, nmpt_c.shape[0] - h), (0, nmpt_c.shape[1] - w)), mode="edge")
        ndsm = np.where(np.isnan(nmt), -1e3, nmpt_c - nmt).astype(np.float32)
        print(f"   braki NMT: {100 * np.isnan(nmt[:h, :w]).mean():.2f}% kadru")
        del nmt

        print("2) Chropowatosc powierzchni (srednie odchylenie w oknie 3 x 3 px)...")
        t = nmpt_c
        rough = ndi.uniform_filter(np.abs(t - ndi.uniform_filter(t, 3)), 3).astype(np.float32)

        def pred_a(prog):
            return lambda k, sl: bez_malych(ndsm[sl] > prog)

        def gladkie(b, r, prog_r):
            """Zostawia obiekty o gladkim wnetrzu (dach), usuwa chropowate (korony drzew).
            Chropowatosc mierzymy wewnatrz obiektu (po erozji o 2 px), bo krawedzie dachow tez sa 'ostre'.
            Obiekty zbyt male, by miec wnetrze, zostawiamy (decyduje o nich filtr rozmiaru)."""
            lab, n = ndi.label(b)
            if n == 0:
                return b
            er = ndi.binary_erosion(b, iterations=2)
            cnt = np.bincount(lab[er], minlength=n + 1)
            sr = np.bincount(lab[er], weights=r[er], minlength=n + 1) / np.maximum(cnt, 1)
            ok = (cnt == 0) | (sr < prog_r)
            ok[0] = False
            return ok[lab]

        def pred_b(prog):
            p, pr = prog
            return lambda k, sl: bez_malych(gladkie(ndsm[sl] > p, rough[sl], pr))

        if prog_a is None:                               # wybor progu tylko na walidacji (Warszawa)
            print("3) Wybor progu nDSM na danych walidacyjnych:")
            best = {}
            siatka = {"A": PROGI, "B": [(p, r) for p in PROGI for r in PROGI_R]}
            for nazwa, fn in (("A", pred_a), ("B", pred_b)):
                wyn = {}
                for p in siatka[nazwa]:
                    wyn[p] = metryki(*licz(fn(p), idx, m))[0]
                    print(f"   wariant {nazwa}, prog {p}: IoU {100 * wyn[p]:.1f}")
                best[nazwa] = max(wyn, key=wyn.get)
            prog_a, prog_b = best["A"], best["B"]
            out.append(f"Progi wybrane na Warszawie (walidacja): A nDSM > {prog_a} m; "
                       f"B nDSM > {prog_b[0]} m i chropowatosc wnetrza < {prog_b[1]} m")

        print("4) Metryki...")
        nmt_t = np.load(f"{prefix}_nmt.npy", mmap_mode="r")
        unet = np.zeros((len(idx), PATCH, PATCH), bool)
        with torch.no_grad():
            for i in range(0, len(idx), 8):
                x = torch.tensor(np.asarray(nmt_t[i:i + 8], dtype=np.float32)).unsqueeze(1).to(dev)
                unet[i:i + 8] = (torch.sigmoid(model(x)) > 0.5).cpu().numpy()[:, 0]
        out.append(f"\n{miasto} ({rola}), {len(idx)} kafelkow")
        out.append(wiersz("U-Net (ta praca)", *licz(lambda k, sl: unet[k], idx, m)))
        out.append(wiersz(f"nDSM > {prog_a} m (A)", *licz(pred_a(prog_a), idx, m)))
        out.append(wiersz(f"nDSM > {prog_b[0]} m, gladkie (B)", *licz(pred_b(prog_b), idx, m)))
        print("\n".join(out[-3:]))
        del ndsm, rough, nmpt_c, m, unet

    Path("baseline_wynik.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n" + "\n".join(out) + "\n\nZapisano baseline_wynik.txt")


if __name__ == "__main__":
    main()
