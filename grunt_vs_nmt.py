"""
grunt_vs_nmt.py - porownanie gruntu oszacowanego z NMPT (am.estimate_ground) z oficjalnym NMT
dla kadrow z artykulu (sekcja 4.5).

Dla kazdego miasta:
  1. wycina ten sam kadr NMPT co gify_miasta.py (te same srodki i poziomy wody),
  2. pobiera oficjalny NMT z Geoportalu (WCS, 0,5 m, EVRF2007) albo bierze plik z --nmt,
  3. liczy blad oszacowania (srednia, MAE, RMSE, 95. percentyl) osobno dla terenu odkrytego,
     pod budynkami i pod roslinnoscia,
  4. puszcza te sama symulacje dwa razy - na gruncie oszacowanym i na NMT - z maska BDOT10k
     (zeby roznica wynikala tylko z gruntu, a nie z segmentacji) i porownuje zalanie.

UZYCIE (w folderze z NMPT_*.tif, maskami, wcs_fetch.py, gify_miasta.py, wyniki_symulacji.py):
  python grunt_vs_nmt.py                               <- Wroclaw i Bydgoszcz (kadry 1 km, ok. 5 min pobierania na miasto)
  python grunt_vs_nmt.py --miasta wroclaw
  python grunt_vs_nmt.py --miasta poznan warszawa      <- kadry 2 km, ok. 20 min pobierania na miasto
  python grunt_vs_nmt.py --nmt wroclaw moj_nmt.tif     <- wlasny plik NMT zamiast pobierania

Pobrany NMT zapisuje sie jako NMT_<miasto>_kadr.tif i przy kolejnym uruchomieniu nie jest pobierany ponownie.
Wyniki: folder grunt_nmt/ (podsumowanie.txt, krzywa_<miasto>.csv, fig_grunt_nmt_<miasto>.png)
"""
import argparse
import math
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import gify_miasta as gm
ws, am, fe, MIASTA = gm.ws, gm.am, gm.fe, gm.MIASTA


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--miasta", nargs="+", default=["wroclaw", "bydgoszcz"], choices=list(gm.KADRY))
    p.add_argument("--nmt", nargs=2, action="append", metavar=("MIASTO", "PLIK"), help="wlasny plik NMT")
    p.add_argument("--max-rise", type=float, default=8.0)
    p.add_argument("--step", type=float, default=0.1)
    p.add_argument("--workers", type=int, default=4, help="rownolegle zapytania do Geoportalu")
    p.add_argument("--out", default="grunt_nmt")
    return p.parse_args()


def pobierz_nmt(m, bounds, workers):
    """NMT z Geoportalu dla kadru z zapasem jednego kafelka; zapis do NMT_<m>_kadr.tif."""
    import rasterio
    from rasterio.transform import from_origin
    import wcs_fetch as wf
    path = f"NMT_{m}_kadr.tif"
    if os.path.exists(path):
        print(f"  NMT z pliku {path} (pobrany wczesniej)")
        return path
    left, bottom, right, top = bounds
    cx, cy = (left + right) / 2, (bottom + top) / 2
    n = math.ceil(max(right - left, top - bottom) / wf.TILE_M) + 1
    lat, lon = wf.pl1992_to_latlon(cx, cy)
    print(f"  Pobieram NMT: {n * n} kafelkow (ok. {n * n * 20 / max(workers, 1) / 60:.0f} min)...")
    t0 = time.time()
    nmt, info = wf.fetch_crop(lat, lon, n, "cache_wcs", workers=workers, layer="nmt",
                              progress=lambda i, k: print(f"    kafelek {i}/{k} ({time.time() - t0:.0f} s)", end="\r"))
    print()
    with rasterio.open(path, "w", driver="GTiff", height=nmt.shape[0], width=nmt.shape[1], count=1,
                       dtype="float32", crs="EPSG:2180", compress="deflate",
                       transform=from_origin(info["e0"], info["n1"], wf.RES, wf.RES)) as dst:
        dst.write(nmt.astype(np.float32), 1)
    print(f"  Zapisano {path} (braki danych {100 * info['nan_frac']:.1f}%)")
    return path


def symuluj(ground, mask, base, rises):
    """Ta sama symulacja co w gify_miasta.policz, ale na podanym gruncie. Zwraca liste poziomow."""
    seed = am.build_river_seed(ground, base, base + 1.0)
    seed |= gm.woda_za_mostami(ground, base, seed)
    bi = am.precompute_buildings(mask > 0.5)
    n_bld = int(bi["valid"].sum())
    base_flood = am.compute_flood_mask(ground, base, seed)
    wyn = []
    for i, r in enumerate(rises):
        wl = base + float(r)
        fl = am.compute_flood_mask(ground, wl, seed)
        if fl.any():
            depth = np.where(fl, np.maximum(wl - ground, 0.0), 0.0).astype(np.float32)
            fb, md = am.flooded_buildings(bi, fl, depth)
        else:
            fb, md = np.zeros(bi["n"] + 1, bool), np.zeros(bi["n"] + 1)
        wyn.append({"rise": float(r), "fl": fl & ~base_flood, "fb": fb,
                    "area": 100 * float((fl & ~base_flood).mean()), "n": int(fb.sum()),
                    "deep": int((fb & (md >= 1.5)).sum())})
        print(f"    poziomy: {i + 1}/{len(rises)}", end="\r")
    print()
    return wyn, n_bld, base_flood


def staty(d):
    d = d[np.isfinite(d)]
    if d.size == 0:
        return dict(n=0, mean=np.nan, mae=np.nan, rmse=np.nan, p95=np.nan)
    return dict(n=d.size, mean=float(d.mean()), mae=float(np.abs(d).mean()),
                rmse=float(np.sqrt((d ** 2).mean())), p95=float(np.percentile(np.abs(d), 95)))


def main():
    from scipy.ndimage import binary_dilation
    a = parse()
    os.makedirs(a.out, exist_ok=True)
    nmty = {m: f for m, f in (a.nmt or [])}
    rises = np.round(np.arange(0.0, a.max_rise + 1e-9, a.step), 3)
    raport = []

    def r_(s=""):
        print(s)
        raport.append(s)

    for m in a.miasta:
        cfg = MIASTA[m]
        km, cx, cy, base = gm.KADRY[m]
        r_(f"\n##### {cfg['nazwa']}: kadr {km:g} km, srodek {cx:.0f} {cy:.0f}, poziom wody {base:.2f} m n.p.m. #####")
        terrain, bounds, _ = ws.wybierz_kadr(cfg["nmpt"], km, (cx, cy))
        mask = fe.read_mask_crop(cfg["maska"], bounds, terrain.shape)
        try:
            plik = nmty.get(m) or pobierz_nmt(m, bounds, a.workers)
            nmt_crop, cover = fe.read_ground_crop(plik, bounds, terrain.shape)
            nmt = fe.prepare_ground(terrain, nmt_crop, cover)
        except Exception as e:
            r_(f"  POMIJAM: nie udalo sie uzyc NMT ({e})")
            continue
        est = am.estimate_ground(terrain, mask)

        # klasy pikseli: koryto (ponizej poziomu wody w NMT), budynki, roslinnosc (usunieta przez estymacje), teren odkryty
        koryto = nmt < base
        bud = binary_dilation(mask > 0.5, iterations=2) & ~koryto
        usuniete = np.abs(est - terrain) > 0.01
        rosl = usuniete & ~bud & ~koryto
        odkr = ~usuniete & ~koryto
        d = est - nmt
        r_(f"  Blad gruntu oszacowanego wzgledem NMT [m] (+ = oszacowanie wyzej niz NMT), bez koryta rzeki:")
        r_(f"  {'obszar':22s} {'% kadru':>8s} {'srednia':>8s} {'MAE':>7s} {'RMSE':>7s} {'P95 |d|':>8s}")
        wiersze = {}
        for nazwa, sel in (("caly kadr", ~koryto), ("teren odkryty", odkr), ("pod budynkami", bud),
                           ("pod roslinnoscia", rosl)):
            s = staty(d[sel])
            wiersze[nazwa] = s
            r_(f"  {nazwa:22s} {100 * sel.mean():8.1f} {s['mean']:+8.2f} {s['mae']:7.2f} {s['rmse']:7.2f} {s['p95']:8.2f}")

        r_("  Symulacja na gruncie oszacowanym...")
        w_est, n_bld, bf_est = symuluj(est, mask, base, rises)
        r_("  Symulacja na NMT...")
        w_nmt, _, bf_nmt = symuluj(nmt, mask, base, rises)

        iou = []
        for fe_, fn_ in zip(w_est, w_nmt):
            u = (fe_["fl"] | fn_["fl"]).sum()
            # IoU tylko gdy zalany teren (bez koryta) to co najmniej 1% kadru - przy kilku pikselach jest przypadkowe
            iou.append(float((fe_["fl"] & fn_["fl"]).sum() / u) if u >= 0.01 * fe_["fl"].size else np.nan)
        dp = np.array([100 * (x["n"] - y["n"]) / max(n_bld, 1) for x, y in zip(w_est, w_nmt)])
        da = np.array([x["area"] - y["area"] for x, y in zip(w_est, w_nmt)])
        r_(f"  Koryto w stanie poczatkowym: {100 * bf_est.mean():.1f}% kadru (grunt oszacowany), {100 * bf_nmt.mean():.1f}% (NMT)")
        r_(f"  Budynki: {n_bld}. Zalane budynki, grunt oszacowany / NMT:")
        r_(f"  {'wzrost[m]':>9s} {'teren% est':>10s} {'teren% NMT':>10s} {'IoU':>6s} {'bud. est':>8s} {'bud. NMT':>8s} {'gl. est':>7s} {'gl. NMT':>7s}")
        for x in sorted(set([0, 1, 2, 3, 4, 5, 6, 7, 8]) & set(np.round(rises, 1))):
            i = int(np.argmin(np.abs(rises - x)))
            r_(f"  {rises[i]:9.1f} {w_est[i]['area']:10.1f} {w_nmt[i]['area']:10.1f} {iou[i]:6.2f} "
               f"{w_est[i]['n']:8d} {w_nmt[i]['n']:8d} {w_est[i]['deep']:7d} {w_nmt[i]['deep']:7d}")
        ok = np.isfinite(iou)
        r_(f"  Roznica odsetka zalanych budynkow (est - NMT): maks. |{np.abs(dp).max():.1f}| pp przy +{rises[np.abs(dp).argmax()]:.1f} m, "
           f"srednio {dp.mean():+.1f} pp (|d| srednio {np.abs(dp).mean():.1f} pp)")
        r_(f"  Roznica zalanego terenu (est - NMT): maks. |{np.abs(da).max():.1f}| pp, srednio {da.mean():+.1f} pp; "
           f"IoU zasiegu wody (bez koryta, poziomy z zalaniem >= 1% kadru) srednio {np.nanmean(iou):.2f}, min. {np.nanmin(np.array(iou)[ok]) if ok.any() else np.nan:.2f}")
        j_e = int(np.diff([x["n"] for x in w_est]).argmax())
        j_n = int(np.diff([x["n"] for x in w_nmt]).argmax())
        r_(f"  Najwiekszy skok zalanych budynkow: +{rises[j_e + 1]:.1f} m (oszacowany), +{rises[j_n + 1]:.1f} m (NMT)")

        with open(os.path.join(a.out, f"krzywa_{m}.csv"), "w", encoding="utf-8") as f:
            f.write(f"# {cfg['nazwa']}: kadr {km:g} km, srodek {cx:.0f} {cy:.0f}, poziom {base:.2f} m, budynki {n_bld}, maska BDOT10k\n")
            f.write("rise_m,area_est,area_nmt,iou,bld_est,bld_nmt,deep_est,deep_nmt\n")
            for i, r in enumerate(rises):
                f.write(f"{r:.2f},{w_est[i]['area']:.3f},{w_nmt[i]['area']:.3f},{iou[i]:.4f},"
                        f"{w_est[i]['n']},{w_nmt[i]['n']},{w_est[i]['deep']},{w_nmt[i]['deep']}\n")
        with open(os.path.join(a.out, f"bledy_{m}.csv"), "w", encoding="utf-8") as f:
            f.write("obszar,procent_kadru,srednia,mae,rmse,p95\n")
            for nazwa, sel in (("caly kadr", ~koryto), ("teren odkryty", odkr), ("pod budynkami", bud), ("pod roslinnoscia", rosl)):
                s = wiersze[nazwa]
                f.write(f"{nazwa},{100 * sel.mean():.2f},{s['mean']:.4f},{s['mae']:.4f},{s['rmse']:.4f},{s['p95']:.4f}\n")

        # rysunek: mapa bledu, histogram, krzywe zalanych budynkow
        k = max(1, terrain.shape[0] // 900)
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.15, 1, 1.1]})
        dm = np.where(koryto, np.nan, d)[::k, ::k]
        im = ax[0].imshow(dm, cmap="RdBu_r", vmin=-2, vmax=2, interpolation="nearest")
        ax[0].set_title("Estimated ground − official DTM [m]")
        ax[0].axis("off")
        fig.colorbar(im, ax=ax[0], shrink=0.8)
        bins = np.linspace(-3, 3, 121)
        for nazwa, sel, kol, en in (("teren odkryty", odkr, "#4a7", "open ground"), ("pod budynkami", bud, "#c33", "under buildings"),
                                    ("pod roslinnoscia", rosl, "#37c", "under vegetation")):
            v = d[sel]
            v = v[np.isfinite(v)]
            if v.size:
                ax[1].hist(np.clip(v, -3, 3), bins=bins, histtype="step", color=kol, lw=1.4, density=True,
                           label=f"{en} (RMSE {wiersze[nazwa]['rmse']:.2f} m)")
        ax[1].set_xlabel("Estimated ground − official DTM [m]")
        ax[1].set_ylabel("Density")
        ax[1].set_yscale("log")
        ax[1].legend(fontsize=8)
        ax[1].set_title("Error distribution (river channel excluded)")
        ax[2].plot(rises, [100 * x["n"] / max(n_bld, 1) for x in w_est], label="estimated ground")
        ax[2].plot(rises, [100 * x["n"] / max(n_bld, 1) for x in w_nmt], "--", label="official DTM")
        ax[2].set_xlabel("Water level rise above initial state [m]")
        ax[2].set_ylabel("Flooded buildings [%]")
        ax[2].grid(alpha=0.3)
        ax[2].legend()
        ax[2].set_title(cfg["nazwa"])
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"fig_grunt_nmt_{m}.png"), dpi=200)
        plt.close(fig)

    with open(os.path.join(a.out, "podsumowanie.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(raport) + "\n")
    print(f"\nZapisano wyniki w folderze {a.out}")


if __name__ == "__main__":
    main()
