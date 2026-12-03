"""
gify_miasta.py - animacje (GIF) symulacji zalania dla kadrow uzytych w artykule.

Te same kadry, poziomy wody i kryteria co w wyniki_symulacji.py (sekcja 4.3), wiec GIF pokazuje
dokladnie to, co opisuja liczby w tekscie. Napisy na animacji sa po angielsku.

UZYCIE (w folderze z plikami NMPT_*.tif i maskami, tak jak wyniki_symulacji.py):
  python gify_miasta.py                          <- wszystkie 4 miasta, maska BDOT10k
  python gify_miasta.py --miasta wroclaw         <- jedno miasto
  python gify_miasta.py --model                  <- maska z sieci (best_model.pth) zamiast BDOT10k
  python gify_miasta.py --miasta warszawa --poziom warszawa 77.4
  python gify_miasta.py --max-rise 6 --step 0.05 --fps 8

Wynik: gify/flood_<miasto>.gif
"""
import argparse
import math
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import wyniki_symulacji as ws          # te same kadry i funkcje co w artykule
am, fe, MIASTA = ws.am, ws.fe, ws.MIASTA

# kadr [km], srodek X, Y (EPSG:2180), poziom wody w stanie poczatkowym [m n.p.m.] - jak w sekcji 4.3
KADRY = {
    "poznan":    (2.0, 360047, 506390, 51.85),      # PP + Stare Miasto
    "bydgoszcz": (1.0, 433700, 584600, 33.15),
    "wroclaw":   (1.0, 361666, 363617, 110.50),
    "warszawa":  (2.0, 640698, 484992, 77.74),      # Czerniakow + Siekierki
}
# kandydaci na nowe kadry: (opis, X, Y) w EPSG:2180
KANDYDACI = {
    "poznan": [("A: PP + Stare Miasto", 360047, 506390),
               ("B: PP Piotrowo + Rataje", 360512, 505987),
               ("C: Stare Miasto + Ostrow Tumski", 360131, 506944),
               ("D: Chwaliszewo + Srodka", 360608, 506986)],
    "warszawa": [("A: Powisle + Port Praski", 638764, 488164),
                 ("B: Stare Miasto + Praga", 637849, 489140),
                 ("C: Solec + Saska Kepa", 639825, 486859),
                 ("D: Czerniakow + Siekierki", 640698, 484992)],
}
RZEKA = {"poznan": "Warta", "bydgoszcz": "Brda", "wroclaw": "Odra", "warszawa": "Wisła"}
KOLORY = np.array([[0, 0, 0, 0],                 # 0 tlo
                   [1.00, 0.84, 0.00, 1],        # 1 zalany < 0,5 m
                   [1.00, 0.60, 0.00, 1],        # 2 zalany 0,5-1,5 m
                   [0.84, 0.00, 0.00, 1],        # 3 zalany >= 1,5 m
                   [0.62, 0.62, 0.62, 1]],       # 4 niezalany
                  dtype=np.float32)


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--miasta", nargs="+", default=list(KADRY), choices=list(KADRY))
    p.add_argument("--max-rise", type=float, default=8.0, help="maks. wzrost poziomu wody [m]")
    p.add_argument("--step", type=float, default=0.1, help="krok wzrostu [m]")
    p.add_argument("--fps", type=int, default=6)
    p.add_argument("--zwolnij", type=float, default=3.0,
                   help="ile razy dluzej trwa klatka, w ktorej zmienia sie liczba zalanych budynkow (1 = bez zwalniania)")
    p.add_argument("--px", type=int, default=900, help="przyblizony bok animacji w pikselach")
    p.add_argument("--out", default="gify")
    p.add_argument("--model", action="store_true", help="maska budynkow z sieci (best_model.pth) zamiast BDOT10k")
    p.add_argument("--srodek", nargs=3, action="append", metavar=("MIASTO", "X", "Y"))
    p.add_argument("--poziom", nargs=2, action="append", metavar=("MIASTO", "M_NPM"))
    p.add_argument("--crop-km", nargs=2, action="append", metavar=("MIASTO", "KM"))
    p.add_argument("--podglad", metavar="MIASTO", choices=list(KANDYDACI),
                   help="szybki podglad kilku kandydatow na kadr (jeden obraz PNG), zeby wybrac miejsce")
    p.add_argument("--kandydat", nargs=3, action="append", metavar=("NAZWA", "X", "Y"),
                   help="podglad: wlasny kandydat (mozna podac kilka razy) zamiast listy wbudowanej")
    p.add_argument("--km", type=float, default=1.0, help="podglad i siatka: bok kadru [km]")
    p.add_argument("--siatka", metavar="MIASTO", choices=list(KADRY),
                   help="przejrzyj siatke kadrow wokol dotychczasowego srodka i pokaz najlepsze")
    p.add_argument("--zasieg-km", type=float, default=2.5, help="siatka: jak daleko od srodka szukac [km]")
    p.add_argument("--krok-m", type=float, default=500.0, help="siatka: odstep miedzy srodkami kadrow [m]")
    p.add_argument("--ile", type=int, default=6, help="siatka: ile najlepszych kadrow pokazac na podgladzie")
    return p.parse_args()


def zaladuj_model():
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
    return pred


def cien(t):
    """Teren w odcieniach szarosci z pelnym kontrastem (najnizszy teren ciemny, najwyzszy jasny)."""
    lo, hi = np.percentile(t, (1, 99))
    return np.clip((t - lo) / max(hi - lo, 1e-6), 0, 1)


def wybierz_poziom(pw):
    """
    Poziom wody w stanie poczatkowym z listy plaskich powierzchni (poziomy_wody).
    Rzeka = najnizsza plaska powierzchnia. NMPT bywa sklejony z nalotow przy roznych stanach wody,
    wiec bierzemy najwyzsza powierzchnie wody lezaca do 1,2 m nad nia (wtedy cale koryto jest wypelnione)
    i dodajemy 0,35 m na szum. Wyzej polozona woda (jaz, jezioro) wraca jako 'inne'.
    """
    rzeka, p_rz = min(pw)                  # woda lezy najnizej; place i ulice sa wyzej
    gora = max(z for z, p in pw if z <= rzeka + 1.2 and (z == rzeka or p >= min(0.8, 0.5 * p_rz)))
    inne = [z for z, p in pw if p >= 0.8 and z > rzeka + 1.2]
    return gora + 0.35, inne


def woda_za_mostami(ground, base, seed, min_px=800, zasieg_px=80):
    """
    Odcinki koryta odciete od reszty rzeki przez mosty. W NMPT most jest przeszkoda (widac jezdnie, nie wode
    pod nia), wiec woda zamknieta miedzy dwoma mostami nie laczy sie z korytem i zostawalaby sucha.
    Dolaczamy do koryta kazdy spojny obszar lezacy ponizej poczatkowego poziomu wody, ktory ma co najmniej
    min_px pikseli (200 m2 przy 0,5 m/px) i lezy nie dalej niz zasieg_px (40 m, szerokosc mostu z zapasem) od wody.
    Zaglebienia daleko od rzeki (wykopy, zjazdy do garazy) zostaja suche.
    """
    from scipy.ndimage import label, distance_transform_edt
    lab, n = label((ground < base) & ~seed)
    if n == 0:
        return np.zeros(ground.shape, bool)
    pole = np.bincount(lab.ravel(), minlength=n + 1)
    duze = pole >= min_px
    duze[0] = False
    dodane = np.zeros(ground.shape, bool)
    woda = seed.copy()
    for _ in range(6):                      # kolejne odcinki za kolejnymi mostami
        blisko = distance_transform_edt(~woda) <= zasieg_px
        kand = np.unique(lab[blisko & duze[lab]])
        kand = kand[kand > 0]
        if kand.size == 0:
            break
        nowe = np.isin(lab, kand)
        dodane |= nowe
        woda |= nowe
        duze[kand] = False
    if dodane.any():
        print(f"  Dolaczono obszary wody odciete od koryta mostami ({100 * dodane.mean():.2f}% kadru)")
    return dodane


def policz(terrain, mask, base, rises, k):
    """Dla kazdego poziomu: maska wody i klasy budynkow (pomniejszone k razy do wyswietlania) + statystyki."""
    ground = am.estimate_ground(terrain, mask)
    seed = am.build_river_seed(ground, base, base + 1.0)
    if np.isnan(terrain).any():
        print(f"  UWAGA: {100 * np.isnan(terrain).mean():.2f}% kadru to brak danych w NMPT")
    seed |= woda_za_mostami(ground, base, seed)
    bi = am.precompute_buildings(mask > 0.5)
    n_bld = int(bi["valid"].sum())
    lab_s, ground_s = bi["lab"][::k, ::k], ground[::k, ::k]
    base_flood = am.compute_flood_mask(ground, base, seed)
    kl = []
    for i, r in enumerate(rises):
        wl = base + float(r)
        fl = am.compute_flood_mask(ground, wl, seed)
        if fl.any():
            depth = np.where(fl, np.maximum(wl - ground, 0.0), 0.0).astype(np.float32)
            fb, md = am.flooded_buildings(bi, fl, depth)
        else:       # am.flooded_buildings nie obsluguje pustej maski wody
            fb, md = np.zeros(bi["n"] + 1, bool), np.zeros(bi["n"] + 1)
        cls = np.full(bi["n"] + 1, 4, np.uint8)
        cls[0] = 0
        cls[fb & (md < 0.5)] = 1
        cls[fb & (md >= 0.5) & (md < 1.5)] = 2
        cls[fb & (md >= 1.5)] = 3
        kl.append({"rise": float(r), "wl": wl, "fl": fl[::k, ::k].copy(), "cls": cls,
                   "area": 100 * float((fl & ~base_flood).mean()), "n": int(fb.sum()), "fb": fb.copy(),
                   "deep": int((fb & (md >= 1.5)).sum())})
        print(f"    poziomy: {i + 1}/{len(rises)}", end="\r")
    print()
    return kl, lab_s, ground_s, n_bld


STALE_KOLORY = [(0xFF, 0xD6, 0x00), (0xFF, 0x99, 0x00), (0xD6, 0x00, 0x00), (0x9E, 0x9E, 0x9E),
                (0x0D, 0x59, 0xE6), (0xFF, 0xFF, 0xFF), (0x10, 0x14, 0x18), (0x0A, 0x16, 0x28)]


def zapisz_gif(fig, update, n_frames, path, czas, sample_idx):
    """
    GIF ze stala paleta, w ktorej kolory klas budynkow i legendy sa zarezerwowane.
    Sama kwantyzacja (am.save_gif_fixed_palette) przy szarym tle potrafi zlac zolty z pomaranczowym.
    """
    from PIL import Image
    brak = getattr(Image, "Dither", Image).NONE
    mc = getattr(Image, "Quantize", Image).MEDIANCUT

    def klatka(i):
        update(i)
        fig.canvas.draw()
        return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())

    cache = {i: klatka(i) for i in sample_idx}
    w, h = next(iter(cache.values())).size
    montaz = Image.new("RGB", (w, h * len(cache)))
    for k, i in enumerate(sorted(cache)):
        montaz.paste(cache[i], (0, k * h))
    n_auto = 256 - len(STALE_KOLORY)
    auto = montaz.quantize(colors=n_auto, method=mc, dither=brak).getpalette()[:3 * n_auto]
    auto += [0] * (3 * n_auto - len(auto))
    pal = Image.new("P", (1, 1))
    pal.putpalette(auto + [c for rgb in STALE_KOLORY for c in rgb])
    klatki = []
    for i in range(n_frames):
        klatki.append((cache.get(i) or klatka(i)).quantize(palette=pal, dither=brak))
        if (i + 1) % 10 == 0 or i + 1 == n_frames:
            print(f"    Klatki: {i + 1}/{n_frames}", end="\r")
    print()
    klatki[0].save(path, save_all=True, append_images=klatki[1:], duration=list(czas), loop=0)   # czas kazdej klatki [ms]


def rozlewanie(p, f, lab_s, prog=0.012, max_etapow=20):
    """
    Klatki posrednie miedzy dwoma poziomami wody, gdy nowo zalany obszar przekracza `prog` kadru.
    Model statyczny zalewa taki obszar w jednym kroku; tu front wody rozchodzi sie od dotychczasowej
    wody (odleglosc liczona po zalanym terenie). To tylko sposob pokazania, nie symulacja czasu.
    """
    from scipy.ndimage import binary_dilation, minimum as nd_min
    nowe = f["fl"] & ~p["fl"]
    if nowe.mean() < prog:
        return []
    dist = np.where(p["fl"], 0.0, np.inf)
    front, it = p["fl"].copy(), 0
    while True:
        # na zmiane sasiedztwo 8 i 4 pikseli, zeby front byl zblizony do okregu, a nie kwadratu
        rosnie = binary_dilation(front, structure=np.ones((3, 3), bool) if it % 2 else None, mask=f["fl"])
        dod = rosnie & ~front
        if not dod.any():
            break
        it += 1
        dist[dod] = it
        front = rosnie
    dist[f["fl"] & ~np.isfinite(dist)] = it          # fragmenty polaczone poza pomniejszonym obrazem
    n_lab = len(f["cls"])
    dojscie = np.asarray(nd_min(np.where(np.isfinite(dist), dist, 1e9), labels=lab_s, index=np.arange(n_lab)))
    etapy = int(np.clip(round(nowe.mean() * 150), 5, max_etapow))
    klatki = []
    for j in range(1, etapy):
        thr = it * j / etapy
        fl = p["fl"] | (f["fl"] & (dist <= thr))
        doszla = dojscie <= thr
        cls = np.where(doszla, f["cls"], p["cls"]).astype(np.uint8)
        fb = np.where(doszla, f["fb"], p["fb"])
        u = (fl & nowe).sum() / max(nowe.sum(), 1)
        klatki.append({"rise": f["rise"], "wl": f["wl"], "fl": fl, "cls": cls, "fb": fb,
                       "area": p["area"] + u * (f["area"] - p["area"]),
                       "n": int(fb.sum()), "deep": int((fb & (cls == 3)).sum())})
    return klatki


def animuj(m, nazwa, terrain, kl, lab_s, ground_s, n_bld, crop_km, zrodlo, path, fps, px, max_rise, k, zwolnij=3.0):
    ter_s = terrain[::k, ::k]              # to samo pomniejszenie co maski wody i budynkow
    fig, ax = plt.subplots(figsize=(px / 100, px / 100 * 1.07), dpi=100)
    fig.patch.set_facecolor("#101418")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.01)
    ax.axis("off")
    ax.imshow(cien(ter_s), cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
    woda = np.zeros((*ter_s.shape, 4), np.float32)
    woda[..., :3] = (0.05, 0.35, 0.90)
    im_w = ax.imshow(woda, interpolation="nearest")
    im_b = ax.imshow(KOLORY[np.zeros_like(lab_s, dtype=np.uint8)], interpolation="nearest")
    ax.set_title(f"Flood simulation — {nazwa}, {RZEKA[m]} river  ({crop_km:g} × {crop_km:g} km)",
                 color="white", fontsize=13, fontweight="bold", pad=8)
    box = dict(facecolor="#0A1628", alpha=0.88, edgecolor="white", linewidth=1.2, boxstyle="round,pad=0.45")
    t1 = ax.text(0.015, 0.985, "", transform=ax.transAxes, color="white", fontsize=11, fontweight="bold",
                 va="top", fontfamily="monospace", bbox=box)
    t2 = ax.text(0.985, 0.985, "", transform=ax.transAxes, color="white", fontsize=10, va="top", ha="right",
                 fontfamily="monospace", bbox=box)
    ax.legend(handles=[mpatches.Patch(facecolor="#0D59E6", label="Water"),
                       mpatches.Patch(facecolor="#9E9E9E", label="Buildings: not flooded"),
                       mpatches.Patch(facecolor="#FFD600", label="Flooded, depth < 0.5 m"),
                       mpatches.Patch(facecolor="#FF9900", label="Flooded, depth 0.5–1.5 m"),
                       mpatches.Patch(facecolor="#D60000", label="Flooded, depth ≥ 1.5 m")],
              loc="lower right", fontsize=9, facecolor="#0A1628", edgecolor="#607D8B", labelcolor="white",
              framealpha=0.9, title=f"Building mask: {zrodlo}", title_fontsize=8).get_title().set_color("white")

    # kolejnosc klatek (lista slownikow jak w `kl`): zatrzymanie na starcie, na kazdym pelnym metrze i na koncu
    # dopoki liczba zalanych budynkow sie nie zmienia, pokazujemy co 0,5 m (szybko); gdy sie zmienia - kazdy krok
    # a gdy sie zmienia, klatka trwa `zwolnij` razy dluzej, zeby bylo widac, co sie zalewa
    t0 = int(1000 / fps)
    seq, czas, ost = [kl[0]], [1000], 0
    for i, f in enumerate(kl[1:], start=1):
        co_pol = abs(f["rise"] * 2 - round(f["rise"] * 2)) < 1e-6
        zmiana = f["n"] != kl[ost]["n"]
        if not (co_pol or zmiana or i == len(kl) - 1):
            continue
        # woda przelala sie przez prog i zajela duzy obszar w jednym kroku: pokaz rozlewanie etapami
        for g in rozlewanie(kl[ost], f, lab_s):
            seq.append(g)
            czas.append(t0)
        seq.append(f)
        czas.append(int(t0 * zwolnij) if zmiana else t0)
        ost = i
        if abs(f["rise"] - round(f["rise"])) < 1e-6 and f["n"] > kl[0]["n"]:
            czas[-1] += 700                      # zatrzymanie na pelnym metrze
    czas[-1] += 2500

    def update(fi):
        f = seq[fi]
        depth = np.where(f["fl"], np.maximum(f["wl"] - ground_s, 0.0), 0.0)
        woda[..., 3] = np.clip(0.50 + 0.35 * depth / max(max_rise, 1.0), 0, 0.90) * f["fl"]
        im_w.set_data(woda)
        im_b.set_data(KOLORY[f["cls"][lab_s]])
        t1.set_text(f"Water level: {f['wl']:7.2f} m a.s.l.\nRise:        {f['rise'] + 0.0:+5.1f} m")
        t2.set_text(f"Flooded area*:     {f['area']:5.1f}%\n"
                    f"Flooded buildings: {100 * f['n'] / max(n_bld, 1):5.1f}%\n"
                    f"  ({f['n']} of {n_bld}; {f['deep']} at ≥ 1.5 m)\n"
                    f"* excluding river channel")

    counts = [f["n"] for f in seq]
    sample = sorted(set(np.linspace(0, len(seq) - 1, 14).astype(int).tolist()
                        + [int(np.argmax(counts)), len(seq) - 1]))
    zapisz_gif(fig, update, len(seq), path, czas, sample)
    # arkusz 6 klatek do artykulu: start, poziomy z ok. 4/25/50/75% koncowej liczby zalanych budynkow, koniec
    from PIL import Image
    koniec = max(kl[-1]["n"], 1)
    wyb = [0, len(kl) - 1]
    for u in (0.04, 0.25, 0.50, 0.75):
        wyb.append(next(i for i, f in enumerate(kl) if f["n"] >= max(1, u * koniec) or i == len(kl) - 1))
    wyb = sorted(set(wyb))
    while len(wyb) < 6:
        si = wyb
        g = max(range(len(si) - 1), key=lambda j: si[j + 1] - si[j])
        if si[g + 1] - si[g] < 2:
            break
        wyb = sorted(wyb + [(si[g] + si[g + 1]) // 2])
    obr = []
    for i in wyb[:6]:
        seq.append(kl[i])
        update(len(seq) - 1)
        fig.canvas.draw()
        obr.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        seq.pop()
    w, h = obr[0].size
    arkusz = Image.new("RGB", (3 * w, 2 * h), "white")
    for j, im in enumerate(obr):
        arkusz.paste(im, ((j % 3) * w, (j // 3) * h))
    arkusz.save(path.replace(".gif", "_klatki.png"))
    plt.close(fig)
    print(f"  Zapisano {path}  ({os.path.getsize(path) / 1024 ** 2:.1f} MB, {len(seq)} klatek, {sum(czas) / 1000:.0f} s)")


def poziomy_wody(terrain):
    """Plaskie powierzchnie >= 0,3% kadru (woda w NMPT jest plaska): lista (poziom [m n.p.m.], pole [%]) od najwiekszej."""
    from scipy.ndimage import uniform_filter, label
    t = terrain.astype(np.float64)
    mu = uniform_filter(t, 9)
    sd = np.sqrt(np.maximum(uniform_filter(t * t, 9) - mu * mu, 0))
    lab, n = label(sd < 0.03)
    if n == 0:
        return []
    pole = np.bincount(lab.ravel())[1:]
    wynik = []
    for i in np.argsort(-pole)[:8]:
        if 100 * pole[i] / t.size < 0.3:
            break
        wynik.append((float(np.median(t[lab == i + 1])), 100 * pole[i] / t.size))
    return wynik


def podglad(a):
    """
    Jeden obraz: wiersz = kandydat na kadr. Kolumny dobierane do przebiegu zalania: stan poczatkowy,
    poczatek zalewania zabudowy, ok. 1/3 i 2/3 koncowej liczby zalanych budynkow, koniec zakresu.
    Maska BDOT10k, poziom wody z danych.
    """
    m = a.podglad
    cfg = MIASTA[m]
    lista = ([(n, float(x), float(y)) for n, x, y in a.kandydat] if a.kandydat else KANDYDACI[m])
    poziomy = {mm: float(v) for mm, v in (a.poziom or [])}
    rises = np.round(np.arange(0.0, a.max_rise + 1e-9, 0.5), 2)
    ncol = 5
    fig, axs = plt.subplots(len(lista), ncol, figsize=(3.4 * ncol, 3.75 * len(lista)), squeeze=False)
    for row, (opis, cx, cy) in enumerate(lista):
        for ax in axs[row]:
            ax.axis("off")
        print(f"\n=== {cfg['nazwa']} / {opis}: srodek {cx:.0f}, {cy:.0f}, kadr {a.km:g} km ===")
        try:
            terrain, bounds, _ = ws.wybierz_kadr(cfg["nmpt"], a.km, (cx, cy))
            mask = fe.read_mask_crop(cfg["maska"], bounds, terrain.shape)
        except Exception as e:
            print(f"  pomijam (kadr poza plikiem lub blad odczytu): {e}")
            continue
        pw = poziomy_wody(terrain)
        print("  plaskie powierzchnie [m n.p.m. / % kadru]: " + ", ".join(f"{z:.2f} / {p:.1f}" for z, p in pw))
        if m in poziomy:
            base = poziomy[m]
        elif pw:
            base, inne = wybierz_poziom(pw)
        else:
            base = am.estimate_river_surface(am.estimate_ground(terrain, mask)) + am.RIVER_MARGIN_M
        if m in poziomy or not pw:
            inne = []
        k = max(1, math.ceil(terrain.shape[1] / 600))
        kl, lab_s, ground_s, n_bld = policz(terrain, mask, base, rises, k)
        tlo = cien(terrain[::k, ::k])
        koniec = max(kl[-1]["n"], 1)
        idx = {0, len(kl) - 1}
        for u in (0.05, 0.35, 0.70):       # pierwsze poziomy, przy ktorych zalane jest >= 5/35/70% koncowej liczby
            idx.add(next(i for i, f in enumerate(kl) if f["n"] >= max(1, u * koniec) or i == len(kl) - 1))
        while len(idx) < ncol:             # uzupelnij srodkiem najwiekszej przerwy
            si = sorted(idx)
            g = max(range(len(si) - 1), key=lambda j: si[j + 1] - si[j])
            if si[g + 1] - si[g] < 2:
                break
            idx.add((si[g] + si[g + 1]) // 2)
        print("  wzrost[m]: zalane budynki   " + "  ".join(f"{f['rise']:g}:{f['n']}" for f in kl))
        for ax, f in zip(axs[row], [kl[i] for i in sorted(idx)]):
            ax.imshow(tlo, cmap="gray", vmin=0, vmax=1)
            w = np.zeros((*f["fl"].shape, 4), np.float32)
            w[f["fl"]] = (0.05, 0.35, 0.90, 0.65)
            ax.imshow(w, interpolation="nearest")
            ax.imshow(KOLORY[f["cls"][lab_s]], interpolation="nearest")
            ax.set_title(f"+{f['rise']:g} m: {f['n']}/{n_bld} bud. ({100 * f['n'] / max(n_bld, 1):.0f}%)", fontsize=9)
        uw = ("   UWAGA: inna woda na " + ", ".join(f"{z:.1f} m" for z in inne)) if inne else ""
        axs[row][0].text(0, 1.13, f"{opis}   --srodek {m} {cx:.0f} {cy:.0f}   poziom wody {base:.2f} m n.p.m.{uw}",
                         transform=axs[row][0].transAxes, fontsize=10, fontweight="bold", va="bottom")
        print(f"  poziom wody {base:.2f} m, budynki {n_bld}{uw}")
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"podglad_{m}.png")
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.9 / (3.75 * len(lista)), bottom=0.01, wspace=0.03, hspace=0.22)
    try:
        fig.savefig(path, dpi=110)
    except OSError:      # Windows: stary plik jest otwarty w przegladarce obrazow
        import time
        path = os.path.join(a.out, f"podglad_{m}_{time.strftime('%H%M%S')}.png")
        fig.savefig(path, dpi=110)
    print("\nZapisano", path)


def siatka(a):
    """
    Przeglada siatke kadrow wokol dotychczasowego srodka i wybiera te, w ktorych zabudowa zalewa sie
    wczesnie i stopniowo. Wynik: tabela w konsoli i podglad najlepszych kadrow (gify/podglad_<miasto>.png).
    """
    m = a.siatka
    cfg = MIASTA[m]
    _, cx0, cy0, poziom0 = KADRY[m]
    n = int(a.zasieg_km * 1000 // a.krok_m)
    rises = np.arange(0.0, a.max_rise + 1e-9, 1.0)
    wyniki = []
    for iy in range(-n, n + 1):
        for ix in range(-n, n + 1):
            cx, cy = cx0 + ix * a.krok_m, cy0 + iy * a.krok_m
            try:
                terrain, bounds, _ = ws.wybierz_kadr(cfg["nmpt"], a.km, (cx, cy))
                mask = fe.read_mask_crop(cfg["maska"], bounds, terrain.shape)
            except Exception:
                continue
            zab = 100 * float((mask > 0.5).mean())
            pw = poziomy_wody(terrain) if zab >= 8 else []
            if not pw:
                continue
            base, inne = wybierz_poziom(pw)
            # jaz/jezioro w kadrze, brak rzeki albo woda na innym poziomie niz rzeka (staw, jezioro zamiast rzeki)
            if inne or (terrain < base).mean() < 0.02 or abs(base - poziom0) > 1.0:
                continue
            # ocena na obrazie pomniejszonym 2x (4x szybciej; do rankingu wystarczy)
            kl, _, _, n_bld = policz(terrain[::2, ::2], mask[::2, ::2], base, rises, 4)
            fr = np.array([f["n"] for f in kl]) / max(n_bld, 1)
            if n_bld < 80 or fr[0] > 0.03:
                continue
            ocena = float(np.minimum(fr[1:], 0.8).mean() - 0.5 * np.diff(fr).max())
            wyniki.append((ocena, cx, cy, base, n_bld, fr))
            print(f"  kadr {cx:.0f} {cy:.0f}: ocena {ocena:+.2f}")
    wyniki.sort(key=lambda w: -w[0])
    print(f"\n=== {cfg['nazwa']}: najlepsze kadry {a.km:g} km (zalane budynki [%] przy +0, +1, ... m) ===")
    for ocena, cx, cy, base, n_bld, fr in wyniki[:12]:
        print(f"  {cx:.0f} {cy:.0f}  ocena {ocena:+.2f}  poziom {base:.2f} m  budynki {n_bld:4d}  "
              + " ".join(f"{100 * x:3.0f}" for x in fr))
    if not wyniki:
        print("  Brak kadrow spelniajacych warunki. Sprobuj wiekszego --zasieg-km.")
        return
    a.podglad = m
    a.kandydat = [(f"#{i + 1} (ocena {w[0]:+.2f})", w[1], w[2]) for i, w in enumerate(wyniki[:a.ile])]
    podglad(a)


def main():
    a = parse()
    if a.siatka:
        return siatka(a)
    if a.podglad:
        return podglad(a)
    srodki = {m: (float(x), float(y)) for m, x, y in (a.srodek or [])}
    poziomy = {m: float(v) for m, v in (a.poziom or [])}
    kadry = {m: float(v) for m, v in (a.crop_km or [])}
    os.makedirs(a.out, exist_ok=True)
    rises = np.round(np.arange(0.0, a.max_rise + 1e-9, a.step), 3)
    pred = zaladuj_model() if a.model else None
    for m in a.miasta:
        cfg = MIASTA[m]
        km, cx, cy, base = KADRY[m]
        km = kadry.get(m, km)
        cx, cy = srodki.get(m, (cx, cy))
        base = poziomy.get(m, base)
        print(f"\n=== {cfg['nazwa']}: kadr {km:g} km, srodek {cx:.0f}, {cy:.0f}, poziom wody {base:.2f} m n.p.m. ===")
        terrain, bounds, _ = ws.wybierz_kadr(cfg["nmpt"], km, (cx, cy))
        if pred is not None:
            mask, zrodlo = fe.predict_mask(terrain, pred), "U-Net (this work)"
        else:
            mask, zrodlo = fe.read_mask_crop(cfg["maska"], bounds, terrain.shape), "BDOT10k"
        k = max(1, math.ceil(terrain.shape[1] / a.px))
        kl, lab_s, ground_s, n_bld = policz(terrain, mask, base, rises, k)
        print(f"  budynki: {n_bld}, przy +0 m zalanych: {kl[0]['n']}, przy +{rises[-1]:g} m: {kl[-1]['n']}")
        wariant = "model" if pred is not None else "BDOT10k"
        with open(os.path.join(a.out, f"krzywa_{m}_{wariant}.csv"), "w", encoding="utf-8") as fcsv:
            fcsv.write(f"# {cfg['nazwa']}: kadr {km:g} km, srodek {cx:.0f} {cy:.0f}, poziom {base:.2f} m n.p.m., budynki {n_bld}\n")
            fcsv.write("rise_m,area_pct_bez_koryta,bld_n,bld_pct,plytko,srednio,gleboko\n")
            for f in kl:
                c = [int((f["fb"] & (f["cls"] == q)).sum()) for q in (1, 2, 3)]
                fcsv.write(f"{f['rise']:.2f},{f['area']:.3f},{f['n']},{100 * f['n'] / max(n_bld, 1):.3f},{c[0]},{c[1]},{c[2]}\n")
        animuj(m, cfg["nazwa"], terrain, kl, lab_s, ground_s, n_bld, km, zrodlo,
               os.path.join(a.out, f"flood_{m}{'_model' if pred is not None else ''}.gif"), a.fps, a.px, a.max_rise, k, a.zwolnij)


if __name__ == "__main__":
    main()