import geopandas as gpd
import rasterio
from rasterio import features

# Ścieżki do plików
plik_nmpt = 'NMPT_WROCLAW_CALOSC.tif'
plik_budynki = 'WROCLAW_BUBD_A.xml'
plik_wynikowy = 'WROCLAW_maska_budynkow.tif'

print("Wczytuję NMPT (szablon)...")
with rasterio.open(plik_nmpt) as src:
    transform = src.transform
    out_shape = src.shape
    meta = src.meta.copy()
    crs = src.crs if src.crs is not None else "EPSG:2180"
    
    # OTO BRAKUJĄCA LINIJKA: Odczytujemy wartości wysokości do macierzy numpy
    numpy_nmpt = src.read(1)

print("Wczytuję wektory budynków...")
gdf = gpd.read_file(plik_budynki)

# Sprawdzamy i ewentualnie korygujemy układ budynków
if gdf.crs != crs:
    print(f"Zmieniam układ budynków na {crs}...")
    gdf = gdf.to_crs(crs)
else:
    print("Układy się zgadzają, pomijam konwersję.")

# Przygotowujemy geometrię do wypalenia (budynek = 1)
shapes = ((geom, 1) for geom in gdf.geometry)

print("Rasteryzuję (wypalam matrycę 0 i 1)...")
maska_numpy = features.rasterize(
    shapes=shapes,
    out_shape=out_shape,
    transform=transform,
    fill=0,
    dtype='uint8'
)

print("Czyszczę puste rogi (NaN) z maski...")
# 1. Szukamy miejsc, gdzie w NMPT nie ma faktycznych danych wysokościowych 
# (w surowych plikach z Geoportalu "Brak Danych" to często wartości <= 0 na krawędziach)
maska_dziur = numpy_nmpt <= 0  

# 2. Wymuszamy twarde zera w tych pustych rogach na masce budynków
maska_numpy[maska_dziur] = 255

# Zapisujemy plik upewniając się, że ma zapisany dobry układ
meta.update(
    dtype=rasterio.uint8,
    count=1,
    nodata=255,
    crs=crs
)

print("Zapisuję plik wynikowy...")
with rasterio.open(plik_wynikowy, 'w', **meta) as out:
    out.write(maska_numpy, 1)

print("Zrobione! Plik 'WROCLAW_maska_budynkow.tif' jest perfekcyjny.")