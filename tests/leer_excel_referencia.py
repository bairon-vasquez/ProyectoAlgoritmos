"""
tests/leer_excel_referencia.py
Lee PruebasIniciales.xlsx (hoja Casos_Referencia) y genera casos_referencia.json.
El Excel es la fuente de verdad; ejecutar para regenerar el JSON.

Uso: python tests/leer_excel_referencia.py
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

EXCEL_PATH = os.path.join(os.path.dirname(__file__), "PruebasIniciales.xlsx")
JSON_PATH  = os.path.join(os.path.dirname(__file__), "casos_referencia.json")


def _parsear_particion(s: str) -> list:
    """Convierte '{A,C}' o '{B}' → [0, 2] o [1]. Letra A=0, B=1, ..."""
    if not isinstance(s, str):
        return []
    letras = re.findall(r'[A-Za-z]', s)
    return sorted(ord(c.upper()) - ord('A') for c in letras)


def _csv_para_n(n: int) -> str:
    return f"data/N{n}C.csv"


def convertir_excel_a_json(excel_path: str, json_path: str) -> None:
    df = pd.read_excel(excel_path, sheet_name="Casos_Referencia")

    cols_req = {"N_sistema", "Estado_inicial", "Alcance", "Mecanismo",
                "n_subsistema", "Particion_P1", "Particion_P2",
                "Phi_raw", "Phi_norm"}
    faltantes = cols_req - set(df.columns)
    if faltantes:
        raise ValueError(f"Columnas faltantes en el Excel: {faltantes}")

    casos = []
    errores = 0
    for i, row in df.iterrows():
        try:
            n         = int(row["N_sistema"])
            estado    = str(int(row["Estado_inicial"])).zfill(n)
            alcance   = str(row["Alcance"]).strip()
            mecanismo = str(row["Mecanismo"]).strip()
            n_sub     = int(row["n_subsistema"])
            p1        = _parsear_particion(str(row["Particion_P1"]))
            p2        = _parsear_particion(str(row["Particion_P2"]))
            phi_raw   = float(row["Phi_raw"])
            phi_norm  = float(row["Phi_norm"])
            metodo_col = "Metodo_referencia"
            metodo    = str(row[metodo_col]).strip() if metodo_col in df.columns else "KQNodes_k2_exhaustivo"

            casos.append({
                "csv":       _csv_para_n(n),
                "estado":    estado,
                "alcance":   alcance,
                "mecanismo": mecanismo,
                "n_sub":     n_sub,
                "referencia": {
                    "biparticion": [p1, p2],
                    "phi_raw":     phi_raw,
                    "phi_norm":    phi_norm,
                    "tiempo_s":    0.0,
                    "metodo":      metodo,
                },
            })
        except Exception as exc:
            print(f"  Fila {i}: error — {exc}")
            errores += 1

    datos = {
        "descripcion": "Casos de referencia generados desde PruebasIniciales.xlsx",
        "metodo_ref":  "KQNodes_k2_exacto (S(n,2) biparticiones evaluadas)",
        "total":       len(casos),
        "casos":       casos,
    }

    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(datos, f, indent=2, ensure_ascii=False)

    print(f"  {len(casos)} casos escritos en {json_path}"
          + (f" ({errores} errores ignorados)" if errores else ""))


if __name__ == "__main__":
    if not os.path.exists(EXCEL_PATH):
        print(f"ERROR: no se encontró {EXCEL_PATH}")
        sys.exit(1)
    convertir_excel_a_json(EXCEL_PATH, JSON_PATH)
    print("Listo.")
