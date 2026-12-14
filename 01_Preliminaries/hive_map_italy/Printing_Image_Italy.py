# -*- coding: utf-8 -*-

"""
Italy hive-location map.

Saves PDF and EPS versions at 290 TeX points wide, with embedded fonts.

Usage:
    python Printing_Image_Italy.py
    python Printing_Image_Italy.py coordinates.csv
    python Printing_Image_Italy.py coordinates.csv --output map.pdf

The CSV needs a latitude column and a longitude column. Names are matched
case-insensitively, exact names first and then any column *containing* a
coordinate token, so 'average_latitude', 'lat_dd' and 'Latitudine' all work.
Separator (',' ';' tab '|') and decimal comma are handled automatically.
"""

import argparse
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader   # for Italy's own outline
import pandas as pd
from pathlib import Path
from shapely.ops import unary_union

# 1. Typography at the final printed size; embed fonts in both vector formats.
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['pdf.use14corefonts'] = False
plt.rcParams['ps.useafm'] = False
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['font.serif'] = ['STIXGeneral', 'DejaVu Serif']
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 9
plt.rcParams['text.usetex'] = False
plt.rcParams['savefig.bbox'] = None

# --- Palette ---------------------------------------------------------------
# Restrained blue-and-neutral palette shared with the MATLAB figures.
SEA        = '#eaf1f6'
LAND_ITALY = '#f8f8f8'   # study country — brought forward
OUTLINE    = '#1f4e79'   # Italy: coast AND Alpine border, in one stroke
ACCENT     = '#c49a2c'   # muted honey-gold hive locations

EXTENT = [6.0, 19.0, 36.2, 47.3]   # W, E, S, N
FIGURE_WIDTH_PT = 290
FIGURE_WIDTH_IN = FIGURE_WIDTH_PT / 72.27  # LaTeX pt, not PDF/PostScript pt

# --- Reading the hive locations ---------------------------------------------
# Exact names are tried first, then any column containing one of the tokens.
LAT_NAMES  = ('lat', 'latitude', 'latitudine', 'y')
LON_NAMES  = ('lon', 'lng', 'long', 'longitude', 'longitudine', 'x')
LAT_TOKENS = ('latitudine', 'latitude', 'lat')
LON_TOKENS = ('longitudine', 'longitude', 'long', 'lng', 'lon')


def _read_table(path):
    """Read the CSV, trying the common separators in turn.

    Sniffing with sep=None is unreliable on Italian exports, where the decimal
    commas outnumber the ';' field separators. Taking the first separator that
    yields more than one column is simpler and harder to fool.
    """
    for sep in (',', ';', '\t', '|'):
        df = pd.read_csv(path, sep=sep)
        if df.shape[1] > 1:
            return df
    return pd.read_csv(path)


def _pick(columns, names, tokens, kind):
    """Find a coordinate column: exact name first, then a token match."""
    lookup = {str(c).strip().lower(): c for c in columns}
    for name in names:
        if name in lookup:
            return lookup[name]
    for token in tokens:                    # most specific token first
        for lowered, original in lookup.items():
            if token in lowered:
                return original
    raise SystemExit(
        f"No {kind} column found. The file has {list(columns)}. "
        f"Rename the column, or add its name to "
        f"{'LAT_NAMES' if kind == 'latitude' else 'LON_NAMES'}."
    )


def _numeric(series):
    """Coerce to float, tolerating a decimal comma ('45,4642')."""
    # NB: test with is_numeric_dtype, not `dtype == object` — pandas can hand
    # back StringDtype, in which case the comma swap would be skipped and every
    # value would silently become NaN.
    if not pd.api.types.is_numeric_dtype(series):
        series = (series.astype(str)
                        .str.strip()
                        .str.replace(r'\s', '', regex=True)
                        .str.replace(',', '.', regex=False))
    return pd.to_numeric(series, errors='coerce')


def load_hives(path):
    df = _read_table(path)
    lat_col = _pick(df.columns, LAT_NAMES, LAT_TOKENS, 'latitude')
    lon_col = _pick(df.columns, LON_NAMES, LON_TOKENS, 'longitude')

    lat = _numeric(df[lat_col])
    lon = _numeric(df[lon_col])

    bad = lat.isna() | lon.isna()
    if bad.any():
        print(f"note: dropped {int(bad.sum())} row(s) with unreadable coordinates")
    lat, lon = lat[~bad].to_numpy(), lon[~bad].to_numpy()

    # Cheap sanity check — catches the two classic import errors before you
    # sit staring at an empty map: swapped columns, or a projected CRS.
    off = ((lon < EXTENT[0]) | (lon > EXTENT[1]) |
           (lat < EXTENT[2]) | (lat > EXTENT[3]))
    if len(lat) and off.all():
        print("WARNING: no point falls inside the map window. Are lat/lon "
              "swapped, or are these projected metres rather than degrees?")
    elif off.any():
        print(f"note: {int(off.sum())} point(s) fall outside the map window "
              f"and will not be drawn")

    print(f"loaded {len(lat)} hive locations from {path} "
          f"(columns '{lat_col}' / '{lon_col}')")
    return lon, lat


parser = argparse.ArgumentParser(description="Draw the Italy hive-location map from a coordinate CSV.")
parser.add_argument("coordinates", nargs="?", type=Path,
                    default=Path(__file__).with_name("hive_average_coordinates.csv"))
parser.add_argument("--output", type=Path,
                    default=Path(__file__).with_name("nature_italy_hive_map.pdf"),
                    help="Output basename ending in .pdf or .eps; both versions are saved.")
args = parser.parse_args()
coordinates_file = args.coordinates.resolve()
figure_file = args.output.resolve()
if figure_file.suffix.lower() not in ('.pdf', '.eps'):
    parser.error("The figure output must end in .pdf or .eps.")
if coordinates_file in (figure_file.with_suffix('.pdf'), figure_file.with_suffix('.eps')):
    parser.error("The figure must not overwrite the coordinate CSV.")
lons, lats = load_hives(coordinates_file)

# 2. Initialize Map Canvas
fig = plt.figure(figsize=(FIGURE_WIDTH_IN, FIGURE_WIDTH_IN * 1.05), dpi=300,
                 facecolor='white')
fig.subplots_adjust(left=0.14, right=0.985, bottom=0.10, top=0.985)
# Albers equal-area instead of PlateCarree: plotting degrees on a square grid
# stretches Italy horizontally by 1/cos(42°) ~ 1.35. Data still goes in as
# lat/lon via transform=PlateCarree(), so nothing below had to change.
proj = ccrs.AlbersEqualArea(central_longitude=12.5, central_latitude=41.5,
                            standard_parallels=(38.0, 45.5))
ax = fig.add_subplot(1, 1, 1, projection=proj)
# Extent cropped tightly around Italy
ax.set_extent(EXTENT, crs=ccrs.PlateCarree())

# 3. Basemap layers. The 50 m Natural Earth geometry is detailed enough at
# manuscript size and produces a much smaller EPS than the 10 m geometry.
MAP_SCALE = '50m'
# Neighbouring land stays unfilled, without national borders or coast outlines.
ax.set_facecolor('white')
ax.add_feature(cfeature.OCEAN.with_scale(MAP_SCALE), facecolor=SEA,
               edgecolor='none', zorder=1)

# 3b. Italy as one continuous outline — the land border through the Alps is
#     drawn by the same stroke as the coast, so the country closes properly
#     instead of fading into a dotted line at the top.
_shp = shpreader.natural_earth(resolution=MAP_SCALE, category='cultural',
                               name='admin_0_countries')
italy = unary_union([r.geometry for r in shpreader.Reader(_shp).records()
                     if 'Italy' in (r.attributes.get('NAME_EN'),
                                    r.attributes.get('NAME'))])
ax.add_geometries([italy], crs=ccrs.PlateCarree(),
                  facecolor=LAND_ITALY, edgecolor='none', zorder=2.5)
ax.add_geometries([italy], crs=ccrs.PlateCarree(),
                  facecolor='none', edgecolor=OUTLINE, linewidth=0.8,
                  zorder=4.5)

# 4. Gridlines & Lat/Lon Coordinate Ticks (Essential Cartography)
gl = ax.gridlines(
    crs=ccrs.PlateCarree(),
    draw_labels=True,
    linewidth=0.3,
    color='#d5dadd',
    alpha=1.0,
    linestyle=(0, (1, 3))      # fine dots read as reference, not as content
)
gl.top_labels = False          # Remove top ticks
gl.right_labels = False        # Remove right ticks
gl.rotate_labels = False       # keep tick labels horizontal
gl.xlabel_style = {'size': 9, 'color': '#4f5963'}
gl.ylabel_style = {'size': 9, 'color': '#4f5963'}

# 5. Data Points (White Border + Alpha to prevent blob overlap)
ax.scatter(
    lons, lats,
    color=ACCENT,
    s=20,                             # Marker area at the final printed size
    edgecolor='white',                # Thin white outline for contrast
    linewidth=0.4,
    alpha=1.0,
    transform=ccrs.PlateCarree(),
    zorder=5,
    rasterized=len(lons) > 5000       # keeps the PDF light for very large n
)

for spine in ax.spines.values():       # frame kept quieter than Italy's outline
    spine.set_edgecolor('#9aa0a6')
    spine.set_linewidth(0.6)

# 6. Export the journal-ready vector figure.
figure_file.parent.mkdir(parents=True, exist_ok=True)
# Do not use bbox_inches='tight': cropping would change the physical width.
for extension in ('.pdf', '.eps'):
    output = figure_file.with_suffix(extension)
    fig.savefig(output, format=extension[1:], bbox_inches=None, facecolor='white')
    print(f"Saved map: {output}")
plt.close(fig)
