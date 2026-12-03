"""
krakow_test.py - niezalezny test segmentacji na Krakowie (miasto testowe, nieuzywane do uczenia
ani do wyboru modelu). Robi wszystko po kolei, mozna przerwac i uruchomic ponownie (pomija gotowe kroki):

  1. NMPT: pyta skorowidze Geoportalu (uklad EVRF2007) o arkusze w kadrze i pobiera najnowszy
     arkusz .asc dla kazdego miejsca do folderu NMPT_PLIKI_KRAKOW/  (ok. 25-40 arkuszy, kilka GB)
  2. skleja arkusze w NMPT_KRAKOW_CALOSC.tif (kadr 9 x 9 km, jak w pozostalych miastach)
  3. BDOT10k: pobiera paczke powiatu 1261 (Krakow), rasteryzuje budynki OT_BUBD_A
     do KRAKOW_maska_budynkow.tif na siatce NMPT (jak rasteryzacja.py)
  4. kafelki: precompute.py -> patches_krakow_nmt.npy / _mask.npy (te same filtry co dla innych miast)
  5. ocena: best_model.pth na WSZYSTKICH kafelkach, IoU / Dice / precyzja / czulosc oraz tercyle
     (jak tabela 1 w artykule). Wynik: ekran + krakow_wynik.txt

UZYCIE (w folderze projektu, tam gdzie precompute.py i best_model.pth):
    python krakow_test.py
    python krakow_test.py --tylko-pobierz      # tylko kroki 1-3
Wymaga: rasterio, geopandas, numpy, torch, segmentation_models_pytorch (jak do treningu).

WAZNE (uczciwy test): wynik liczymy RAZ, tym samym modelem i tymi samymi ustawieniami co dla
pozostalych miast. Nie zmieniamy niczego po zobaczeniu wyniku.
"""
import argparse
import glob
import html
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

# kadr 9 x 9 km w EPSG:2180: Stare Miasto, Kazimierz, Podgorze i odcinek Wisly (Rynek ok. 567067, 244247)
BBOX = (563000.0, 239300.0, 572000.0, 248300.0)          # xmin, ymin, xmax, ymax
KROK_SIATKI = 600.0                                        # co ile metrow pytamy skorowidz
WMS = "https://mapy.geoportal.gov.pl/wss/service/PZGIK/NMPT/WMS/"
USLUGI = ["SkorowidzeUkladEVRF2007", "SkorowidzeWgAktualnosci"]
BDOT_URLS = ["https://opendata.geoportal.gov.pl/bdot10k/schemat2021/12/1261_GML.zip",
             "https://opendata.geoportal.gov.pl/bdot10k/12/1261_GML.zip"]
FOLDER_ARK = Path("NMPT_PLIKI_KRAKOW")
NMPT_TIF = Path("NMPT_KRAKOW_CALOSC.tif")
MASKA_TIF = Path("KRAKOW_maska_budynkow.tif")
PREFIX = "patches_krakow"
HEAD = {"User-Agent": "Mozilla/5.0 (flood-risk-research)"}


def pobierz_tekst(url, params=None, proby=4):
    if params:
        url = url + "?" + urllib.parse.urlencode(params)
    for p in range(proby):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEAD), timeout=90) as r:
                return r.read().decode("utf-8", errors="replace")
        except Exception as e:
            if p == proby - 1:
                raise
            time.sleep(3 * (p + 1))


def pobierz_plik(url, cel, proby=4):
    cel = Path(cel)
    if cel.exists() and cel.stat().st_size > 0:
        return
    tmp = cel.with_suffix(cel.suffix + ".part")
    for p in range(proby):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEAD), timeout=300) as r, open(tmp, "wb") as f:
                while True:
                    blok = r.read(1 << 20)
                    if not blok:
                        break
                    f.write(blok)
            tmp.replace(cel)
            return
        except Exception:
            if p == proby - 1:
                raise
            time.sleep(5 * (p + 1))


# ---------------------------------------------------------------- 1. arkusze NMPT
def warstwy_nmpt(usluga):
    cap = pobierz_tekst(WMS + usluga, {"SERVICE": "WMS", "REQUEST": "GetCapabilities"})
    nazwy = list(dict.fromkeys(re.findall(r"<Name>([^<]+)</Name>", cap)))
    w = []
    for n in nazwy:
        m = re.search(r"NMPT\D*(\d{4})", n)
        if m:
            w.append((int(m.group(1)), n))
    return [n for _, n in sorted(w, reverse=True)]          # najnowsze najpierw


def adresy_w_punkcie(usluga, warstwa, x, y):
    base = {"SERVICE": "WMS", "VERSION": "1.1.1", "REQUEST": "GetFeatureInfo", "LAYERS": warstwa,
            "QUERY_LAYERS": warstwa, "STYLES": "", "SRS": "EPSG:2180",
            "BBOX": f"{x - 50},{y - 50},{x + 50},{y + 50}", "WIDTH": 101, "HEIGHT": 101,
            "X": 50, "Y": 50, "FEATURE_COUNT": 20, "FORMAT": "image/png", "INFO_FORMAT": "text/html"}
    try:
        s = html.unescape(pobierz_tekst(WMS + usluga, base))
    except Exception:
        return [], []
    urls = sorted(set(re.findall(r"https?://opendata\.geoportal\.gov\.pl/NumDaneWys/NMPT/[^\"'<>\s]+?\.asc", s)))
    daty = sorted(set(re.findall(r"\d{4}-\d{2}-\d{2}", s)))
    return urls, daty


def krok1_arkusze():
    lista = FOLDER_ARK / "lista_arkuszy.txt"
    FOLDER_ARK.mkdir(exist_ok=True)
    if lista.exists():
        wpisy = [l.split("\t") for l in lista.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"1) Lista arkuszy juz jest ({len(wpisy)} arkuszy), pomijam odpytywanie skorowidza.")
    else:
        usluga, warstwy = None, []
        for u in USLUGI:
            try:
                warstwy = warstwy_nmpt(u)
            except Exception as e:
                print(f"   usluga {u} niedostepna: {e}")
                continue
            if warstwy:
                usluga = u
                break
        if not usluga:
            sys.exit("Nie udalo sie pobrac listy warstw skorowidza NMPT.")
        print(f"1) Skorowidz: {usluga}, warstwy od najnowszej: {', '.join(warstwy)}")
        xs = np.arange(BBOX[0] + KROK_SIATKI / 2, BBOX[2], KROK_SIATKI)
        ys = np.arange(BBOX[1] + KROK_SIATKI / 2, BBOX[3], KROK_SIATKI)
        znalezione = {}                                     # url -> (warstwa, daty)
        n, t0 = len(xs) * len(ys), time.time()
        for i, (x, y) in enumerate((x, y) for y in ys for x in xs):
            for w in warstwy:                               # najnowszy arkusz, ktory pokrywa ten punkt
                urls, daty = adresy_w_punkcie(usluga, w, x, y)
                if urls:
                    for u in urls:
                        znalezione.setdefault(u, (w, " ".join(daty)))
                    break
            print(f"   punkt {i + 1}/{n}, arkuszy: {len(znalezione)} ({time.time() - t0:.0f} s)", end="\r")
        print()
        if not znalezione:
            sys.exit("Skorowidz nie zwrocil zadnych arkuszy dla kadru - sprawdz polaczenie lub BBOX.")
        kolej = {w: i for i, w in enumerate(warstwy)}
        wpisy = sorted(([u, w, d] for u, (w, d) in znalezione.items()), key=lambda e: kolej.get(e[1], 99))
        lista.write_text("\n".join("\t".join(e) for e in wpisy) + "\n", encoding="utf-8")
    print(f"   Pobieram {len(wpisy)} arkuszy do {FOLDER_ARK}/ (pliki .asc ok. 100-150 MB kazdy)...")
    for i, (u, w, d) in enumerate(wpisy, 1):
        cel = FOLDER_ARK / u.rsplit("/", 1)[1]
        print(f"   {i}/{len(wpisy)} {cel.name} [{w}]", end="\r")
        pobierz_plik(u, cel)
    print()
    lata = {}
    for _, w, d in wpisy:
        lata.setdefault(w, set()).update(d.split())
    for w, d in lata.items():
        print(f"   {w}: daty w skorowidzu {', '.join(sorted(d)) or '-'}")
    return wpisy


# ---------------------------------------------------------------- 2. mozaika
def krok2_mozaika(wpisy):
    if NMPT_TIF.exists():
        print(f"2) {NMPT_TIF} juz jest, pomijam.")
        return
    import rasterio
    from rasterio.merge import merge
    pliki = [FOLDER_ARK / u.rsplit("/", 1)[1] for u, _, _ in wpisy]    # najnowsze najpierw = wygrywaja
    pliki = [p for p in pliki if p.exists()]
    print(f"2) Sklejam {len(pliki)} arkuszy w {NMPT_TIF} (kadr {BBOX})...")
    src = [rasterio.open(p) for p in pliki]
    mozaika, tr = merge(src, bounds=BBOX, res=0.5, nodata=-9999.0, method="first")
    meta = src[0].meta.copy()
    meta.update(driver="GTiff", height=mozaika.shape[1], width=mozaika.shape[2], transform=tr,
                crs="EPSG:2180", dtype="float32", nodata=-9999.0, compress="lzw", tiled=True, BIGTIFF="IF_SAFER")
    with rasterio.open(NMPT_TIF, "w", **meta) as dst:
        dst.write(mozaika.astype(np.float32))
    for s in src:
        s.close()
    braki = float((mozaika[0] <= -9000).mean())
    print(f"   Zapisano {NMPT_TIF}: {mozaika.shape[2]} x {mozaika.shape[1]} px, braki danych {100 * braki:.2f}%")


# ---------------------------------------------------------------- 3. maska BDOT10k
def krok3_maska():
    if MASKA_TIF.exists():
        print(f"3) {MASKA_TIF} juz jest, pomijam.")
        return
    xml = sorted(glob.glob("**/*1261*OT_BUBD_A.xml", recursive=True))
    if not xml:
        zipp = Path("BDOT10k_1261_GML.zip")
        if not zipp.exists():
            for u in BDOT_URLS:
                try:
                    print(f"3) Pobieram BDOT10k Krakowa: {u}")
                    pobierz_plik(u, zipp)
                    break
                except Exception as e:
                    print(f"   nie udalo sie ({e})")
        if not zipp.exists():
            sys.exit("Nie udalo sie pobrac BDOT10k. Pobierz recznie z geoportal.gov.pl (Pobieranie danych -> BDOT10k,\n"
                     "powiat 1261 Krakow, format GML), wypakuj plik *OT_BUBD_A.xml do tego folderu i uruchom ponownie.")
        with zipfile.ZipFile(zipp) as z:
            nazwy = [n for n in z.namelist() if n.endswith("OT_BUBD_A.xml")]
            if not nazwy:
                sys.exit("W paczce BDOT10k nie ma pliku OT_BUBD_A.xml.")
            z.extract(nazwy[0], "BDOT10k_1261")
        xml = sorted(glob.glob("**/*OT_BUBD_A.xml", recursive=True))
        xml = [x for x in xml if "1261" in x] or xml
    import geopandas as gpd
    import rasterio
    from rasterio import features
    print(f"3) Rasteryzuje budynki z {xml[0]} ...")
    with rasterio.open(NMPT_TIF) as src:
        transform, shape, crs = src.transform, src.shape, src.crs or "EPSG:2180"
        meta = src.meta.copy()
    gdf = gpd.read_file(xml[0])
    if gdf.crs is not None and str(gdf.crs) != str(crs):
        gdf = gdf.to_crs(crs)
    gdf = gdf.cx[BBOX[0]:BBOX[2], BBOX[1]:BBOX[3]]
    maska = features.rasterize(((g, 1) for g in gdf.geometry if g is not None), out_shape=shape,
                               transform=transform, fill=0, dtype="uint8")
    meta.update(dtype="uint8", nodata=None, count=1, compress="lzw")
    with rasterio.open(MASKA_TIF, "w", **meta) as dst:
        dst.write(maska, 1)
    print(f"   Zapisano {MASKA_TIF}: {len(gdf)} budynkow, {100 * maska.mean():.1f}% kadru")


# ---------------------------------------------------------------- 4-5. kafelki i ocena
def krok4_kafelki():
    from precompute import precompute
    print("4) Kafelki (precompute.py, te same filtry co dla pozostalych miast):")
    precompute(str(NMPT_TIF), str(MASKA_TIF), PREFIX)


def krok5_ocena():
    import torch
    import segmentation_models_pytorch as smp
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load("best_model.pth", map_location=dev, weights_only=False)
    model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=1, classes=1).to(dev)
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    model.eval()
    nmt = np.load(f"{PREFIX}_nmt.npy", mmap_mode="r")
    maska = np.load(f"{PREFIX}_mask.npy", mmap_mode="r")
    n = len(nmt)
    print(f"5) Ocena best_model.pth na {n} kafelkach Krakowa ({dev})...")
    tp = np.zeros(n); fp = np.zeros(n); fn = np.zeros(n)
    with torch.no_grad():
        for i in range(0, n, 8):
            x = torch.tensor(np.asarray(nmt[i:i + 8], dtype=np.float32)).unsqueeze(1).to(dev)
            p = (torch.sigmoid(model(x)) > 0.5).cpu().numpy()[:, 0]
            g = np.asarray(maska[i:i + 8]) > 0.5
            tp[i:i + 8] = (p & g).sum(axis=(1, 2)); fp[i:i + 8] = (p & ~g).sum(axis=(1, 2)); fn[i:i + 8] = (~p & g).sum(axis=(1, 2))
            print(f"   {min(i + 8, n)}/{n}", end="\r")
    print()

    def wsk(s):
        T, F, N = tp[s].sum(), fp[s].sum(), fn[s].sum()
        iou = T / (T + F + N); return iou, 2 * T / (2 * T + F + N), T / (T + F), T / (T + N)

    t = n // 3                                               # kafelki posortowane malejaco po liczbie budynkow
    wiersze = [("caly zbior", slice(None)), ("duzo budynkow (gorny tercyl)", slice(0, t)),
               ("malo budynkow (dolny tercyl)", slice(n - t, n))]
    out = [f"Krakow (test), {n} kafelkow, model best_model.pth, kadr {BBOX}"]
    for nazwa, s in wiersze:
        iou, dice, prec, rec = wsk(s)
        out.append(f"  {nazwa:30s} IoU {100 * iou:5.1f}% | Dice {100 * dice:5.1f}% | precyzja {100 * prec:5.1f}% | czulosc {100 * rec:5.1f}%")
    print("\n".join(out))
    Path("krakow_wynik.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("Zapisano krakow_wynik.txt")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--tylko-pobierz", action="store_true", help="tylko kroki 1-3 (pobranie, mozaika, maska)")
    args = a.parse_args()
    wpisy = krok1_arkusze()
    krok2_mozaika(wpisy)
    krok3_maska()
    if args.tylko_pobierz:
        return
    krok4_kafelki()
    krok5_ocena()


if __name__ == "__main__":
    main()
