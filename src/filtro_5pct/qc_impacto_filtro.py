"""
Script nuevo (no es una copia de Carmen): cuantifica el impacto de filtrar los
tiles de 1700 um a aquellos con area de Tumor Y de Muscle >= 5% del area
geometrica real del tile (mismo criterio que la copia filtrada de A1_EDA.py).

Responde a: cuantos tiles/casos sobreviven al filtro, por caso y en global,
que caso pierde todos sus tiles, y como cambia la composicion tisular media
antes vs despues de filtrar.
"""

from pathlib import Path

REPO_ROOT     = Path(__file__).resolve().parents[2]
FOLDER_TSV    = REPO_ROOT / "data" / "raw" / "Segmentation" / "1700_microns"
OUTPUT_FOLDER = REPO_ROOT / "output" / "filtro_5pct" / "qc"

MIN_PCT_TUMOR  = 0.05
MIN_PCT_MUSCLE = 0.05

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
def out(f): return os.path.join(OUTPUT_FOLDER, f)

filas_caso = []
filas_tile = []

for file in sorted(os.listdir(FOLDER_TSV)):
    if not file.endswith(".tsv"):
        continue
    case = file.replace("_objects.tsv", "")
    df = pd.read_csv(os.path.join(FOLDER_TSV, file), sep='\t').fillna(0)

    env_w_mm = (df['Object Info (tile) - Envelope right'] - df['Object Info (tile) - Envelope left']).abs()
    env_h_mm = (df['Object Info (tile) - Envelope bottom'] - df['Object Info (tile) - Envelope top']).abs()
    area_tile_um2 = env_w_mm * env_h_mm * 1e6

    pct_tumor  = df['Area (um2) (Tumor)']  / area_tile_um2
    pct_muscle = df['Area (um2) (Muscle)'] / area_tile_um2
    pct_stroma = df['Area (um2) (Stroma)'] / area_tile_um2
    pasa = (pct_tumor >= MIN_PCT_TUMOR) & (pct_muscle >= MIN_PCT_MUSCLE)

    for i in range(len(df)):
        filas_tile.append(dict(
            case=case, pasa_filtro=bool(pasa.iloc[i]),
            pct_tumor=pct_tumor.iloc[i], pct_muscle=pct_muscle.iloc[i],
            pct_stroma=pct_stroma.iloc[i],
        ))

    n_total = len(df)
    n_pass  = int(pasa.sum())
    filas_caso.append(dict(
        case=case, tiles_totales=n_total, tiles_tras_filtro=n_pass,
        pct_tiles_retenidos=n_pass / n_total if n_total else np.nan,
        caso_perdido=(n_pass == 0),
    ))

df_caso = pd.DataFrame(filas_caso).sort_values('pct_tiles_retenidos')
df_tile = pd.DataFrame(filas_tile)

df_caso.to_csv(out("impacto_filtro_por_caso.csv"), index=False)

casos_perdidos = df_caso[df_caso['caso_perdido']]['case'].tolist()

resumen = f"""IMPACTO DEL FILTRO >=5% TUMOR Y >=5% MUSCLE (area geometrica del tile) — 1700 um
{'='*70}
Casos totales                 : {len(df_caso)}
Casos que pierden TODOS sus tiles : {len(casos_perdidos)}  {casos_perdidos}
Casos que conservan algun tile    : {len(df_caso) - len(casos_perdidos)}

Tiles totales (antes del filtro)  : {len(df_tile)}
Tiles tras el filtro              : {int(df_tile['pasa_filtro'].sum())}  ({df_tile['pasa_filtro'].mean():.1%})

Tiles retenidos por caso (de los {len(df_caso) - len(casos_perdidos)} casos que conservan al menos 1 tile):
  mediana : {df_caso.loc[~df_caso['caso_perdido'], 'tiles_tras_filtro'].median():.0f}
  min-max : {df_caso.loc[~df_caso['caso_perdido'], 'tiles_tras_filtro'].min():.0f} - {df_caso.loc[~df_caso['caso_perdido'], 'tiles_tras_filtro'].max():.0f}

Composicion tisular media por tile — ANTES del filtro (todos los tiles, n={len(df_tile)}):
  %tumor  : media={df_tile['pct_tumor'].mean():.1%}  mediana={df_tile['pct_tumor'].median():.1%}
  %muscle : media={df_tile['pct_muscle'].mean():.1%}  mediana={df_tile['pct_muscle'].median():.1%}
  %stroma : media={df_tile['pct_stroma'].mean():.1%}  mediana={df_tile['pct_stroma'].median():.1%}

Composicion tisular media por tile — DESPUES del filtro (n={int(df_tile['pasa_filtro'].sum())}):
  %tumor  : media={df_tile.loc[df_tile['pasa_filtro'],'pct_tumor'].mean():.1%}  mediana={df_tile.loc[df_tile['pasa_filtro'],'pct_tumor'].median():.1%}
  %muscle : media={df_tile.loc[df_tile['pasa_filtro'],'pct_muscle'].mean():.1%}  mediana={df_tile.loc[df_tile['pasa_filtro'],'pct_muscle'].median():.1%}
  %stroma : media={df_tile.loc[df_tile['pasa_filtro'],'pct_stroma'].mean():.1%}  mediana={df_tile.loc[df_tile['pasa_filtro'],'pct_stroma'].median():.1%}
"""
print(resumen)
with open(out("resumen.txt"), "w") as f:
    f.write(resumen)


# FIGURA 1: tiles retenidos por caso (barra), casos perdidos en rojo

fig, ax = plt.subplots(figsize=(14, max(6, len(df_caso) * 0.18)))
colors = ['#C0392B' if p else '#2E7D32' for p in df_caso['caso_perdido']]
ax.barh(df_caso['case'], df_caso['tiles_totales'], color='#DDDDDD', label='Tiles totales')
ax.barh(df_caso['case'], df_caso['tiles_tras_filtro'], color=colors, label='Tiles tras filtro')
ax.set_xlabel('Numero de tiles')
ax.set_title('Impacto del filtro 5% tumor+muscle por caso (1700 um)\nrojo = caso pierde todos sus tiles', fontsize=12, fontweight='bold')
ax.tick_params(axis='y', labelsize=6)
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig(out("tiles_retenidos_por_caso.png"), dpi=180, bbox_inches='tight')
plt.close()

# FIGURA 2: composicion antes vs despues (histogramas)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, col, nombre in zip(axes, ['pct_tumor', 'pct_muscle', 'pct_stroma'],
                            ['% Tumor', '% Muscle', '% Stroma']):
    ax.hist(df_tile[col], bins=40, alpha=0.5, label='Antes (todos)', color='gray', density=True)
    ax.hist(df_tile.loc[df_tile['pasa_filtro'], col], bins=40, alpha=0.6,
            label='Despues (filtrado)', color='#1565C0', density=True)
    ax.axvline(0.05, color='crimson', ls='--', lw=1, label='umbral 5%')
    ax.set_title(nombre, fontweight='bold')
    ax.set_xlabel('Fraccion del area del tile')
    ax.legend(fontsize=8)
plt.suptitle('Composicion tisular por tile — antes vs despues del filtro (1700 um)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(out("composicion_antes_despues.png"), dpi=180, bbox_inches='tight')
plt.close()

print(f"Guardado en: {OUTPUT_FOLDER}")
