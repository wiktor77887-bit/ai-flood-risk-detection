"""
daty_nalotow.py - pyta Geoportal (skorowidze NMPT wg aktualnosci) o arkusze lezace w srodkach
czterech kadrow z artykulu i wypisuje to, co zwroci usluga (m.in. aktualnosc danych).

UZYCIE:  python daty_nalotow.py            (wymaga tylko dostepu do internetu)
Wynik wypisuje na ekran i zapisuje do daty_nalotow.txt
"""
import html
import re
import urllib.parse
import urllib.request

BAZA = "https://mapy.geoportal.gov.pl/wss/service/PZGIK/NMPT/WMS/"
USLUGI = ["SkorowidzeUkladKRON86", "SkorowidzeUkladEVRF2007", "SkorowidzeWgAktualnosci"]
KADRY = {                       # X (wschod), Y (polnoc) w EPSG:2180 - jak w gify_miasta.py
    "Poznan":    (360047, 506390),
    "Bydgoszcz": (433700, 584600),
    "Wroclaw":   (361666, 363617),
    "Warszawa":  (640698, 484992),
}


def pobierz(url, params):
    req = urllib.request.Request(url + "?" + urllib.parse.urlencode(params), headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", errors="replace")


def tekst(odp):
    odp = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", odp, flags=re.S | re.I)
    odp = re.sub(r"</(tr|p|div|li|h\d)>|<br\s*/?>", "\n", odp, flags=re.I)
    odp = re.sub(r"</t[dh]>", " | ", odp, flags=re.I)
    odp = html.unescape(re.sub(r"<[^>]+>", " ", odp))
    return "\n".join(l.strip() for l in odp.splitlines() if l.strip())


def main():
    wyj = []

    def p(s=""):
        print(s)
        wyj.append(s)

    for usluga in USLUGI:
        url = BAZA + usluga
        p(f"\n########## usluga {usluga} ##########")
        try:
            cap = pobierz(url, {"SERVICE": "WMS", "REQUEST": "GetCapabilities"})
        except Exception as e:
            p(f"  niedostepna: {e}")
            continue
        zapytaj(url, cap, p)
    with open("daty_nalotow.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(wyj))
    print("\nZapisano daty_nalotow.txt")


def zapytaj(url, cap, p):
    warstwy = list(dict.fromkeys(re.findall(r"<Layer[^>]*queryable=\"1\"[^>]*>\s*<Name>([^<]+)</Name>", cap)))
    if not warstwy:
        warstwy = list(dict.fromkeys(re.findall(r"<Name>([^<]+)</Name>", cap)))[1:]
    p("Warstwy uslugi: " + ", ".join(warstwy))
    for miasto, (x, y) in KADRY.items():
        p(f"\n===== {miasto}: X={x} Y={y} =====")
        for w in warstwy:
            base = {"SERVICE": "WMS", "VERSION": "1.1.1", "REQUEST": "GetFeatureInfo", "LAYERS": w,
                    "QUERY_LAYERS": w, "STYLES": "", "SRS": "EPSG:2180",
                    "BBOX": f"{x - 50},{y - 50},{x + 50},{y + 50}", "WIDTH": 101, "HEIGHT": 101,
                    "X": 50, "Y": 50, "FEATURE_COUNT": 20, "FORMAT": "image/png"}
            surowe = ""
            for fmt in ("text/html", "application/vnd.ogc.gml", "text/xml", "text/plain"):
                try:
                    surowe = pobierz(url, {**base, "INFO_FORMAT": fmt})
                except Exception:
                    continue
                if surowe and "exception" not in surowe.lower()[:500]:
                    break
            nazwa = f"daty_raw_{miasto}_{w}.txt"
            with open(nazwa, "w", encoding="utf-8") as f:
                f.write(surowe)
            # pary atrybut-wartosc ukryte w HTML/JS/XML: wypisz fragmenty z datami, godlami i adresami plikow
            czyste = html.unescape(re.sub(r"<[^>]+>", " | ", surowe))
            czyste = re.sub(r"[ \t\r\n|]+(\|[ \t\r\n|]*)+", " | ", czyste)
            trafienia = []
            for m_ in re.finditer(r"\d{4}-\d{2}-\d{2}|\d{2}[.-]\d{2}[.-]\d{4}|[MN]-3\d-\d+-[A-D]-[a-d]-\d-\d|(79807|80271|80282|83232)_\d+", czyste):
                a_, b_ = max(0, m_.start() - 160), min(len(czyste), m_.end() + 160)
                trafienia.append(czyste[a_:b_].strip())
            if trafienia:
                p(f"--- warstwa {w}  (surowa odpowiedz: {nazwa}) ---")
                for t in list(dict.fromkeys(trafienia))[:12]:
                    p("   ..." + t + "...")
            else:
                p(f"--- warstwa {w}: brak dat w odpowiedzi ({len(surowe)} znakow, zapisano {nazwa}) ---")


if __name__ == "__main__":
    main()