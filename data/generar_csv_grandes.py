"""
Genera N20C.csv, N22C.csv y N25C.csv con topología de anillo (voto de mayoría).

Regla de transición:
    X_j(t+1) = 1  si  X_{(j-1)%N}(t) + X_j(t) + X_{(j+1)%N}(t) >= 2
               0  en caso contrario

Convención CSV idéntica a N10C.csv:
    - Fila 0  : encabezado  X0t+1,X1t+1,...,X{N-1}t+1
    - Fila s+1: transiciones del estado s  (bit j del entero = doc-variable X_j)

Compatibilidad con System.desde_csv():
    desde_csv() invierte las columnas al cargar (tpm = tpm_doc[:, ::-1]).
    La topología de anillo es cíclicamente simétrica, así que la inversión
    preserva la conectividad circular.

N=25 completo:
    2^25 = 33 554 432 filas → CSV de ~1.7 GB (topología anillo, 0/1 ASCII).
    Se genera completo. La carga en pandas tarda ~5 min; para uso interactivo
    en la GUI se recomienda System.sintetico(25) que usa una TPM aleatoria
    truncada a 2^20 filas en memoria.

Uso:
    python data/generar_csv_grandes.py
"""

import sys
import os
import time
import numpy as np

ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
sys.path.insert(0, ROOT)

CHUNK = 2 ** 17    # 131 072 filas/bloque → ~12 MB RAM pico por iteración


# ─────────────────────────────────────────────────────────────────────────────
# Kernel de generación de la TPM
# ─────────────────────────────────────────────────────────────────────────────

def _tpm_anillo_chunk(n: int, estados: np.ndarray) -> np.ndarray:
    """
    Calcula la sub-TPM de anillo para un subconjunto de estados (vectorizado).

    Parámetros
    ----------
    n       : número de variables
    estados : 1-D int64 array de índices de estado (bit j = doc-variable X_j)

    Retorna
    -------
    ndarray uint8 de forma (len(estados), n)  con valores 0 o 1
    """
    m   = len(estados)
    tpm = np.empty((m, n), dtype=np.uint8)
    for j in range(n):
        b_p = (estados >> ((j - 1) % n)).astype(np.int16) & 1
        b_c = (estados >> j            ).astype(np.int16) & 1
        b_n = (estados >> ((j + 1) % n)).astype(np.int16) & 1
        tpm[:, j] = ((b_p + b_c + b_n) >= 2).astype(np.uint8)
    return tpm


# ─────────────────────────────────────────────────────────────────────────────
# Escritura eficiente de CSV binario
# ─────────────────────────────────────────────────────────────────────────────

def _escribir_chunk(f, chunk: np.ndarray) -> None:
    """
    Escribe un bloque uint8 de 0/1 como CSV binario puro (sin savetxt).

    Para cada fila produce "v0,v1,...,v{n-1}\\n" mediante codificación
    directa de bytes: '0'=48, ','=44, '1'=49, '\\n'=10.
    ~10× más rápido que np.savetxt para arrays binarios.
    """
    nrows, ncols = chunk.shape
    row_len = 2 * ncols                  # dígitos + separadores (coma o \\n)
    out = np.empty((nrows, row_len), dtype=np.uint8)
    out[:, 0::2] = chunk + 48            # '0'=48 o '1'=49
    out[:, 1::2] = 44                    # ',' por defecto en todas las posiciones impares
    out[:, -1]   = 10                    # '\\n' sustituye la última coma
    f.write(out.tobytes())


# ─────────────────────────────────────────────────────────────────────────────
# Función principal de generación
# ─────────────────────────────────────────────────────────────────────────────

def generar(n: int, max_filas: int | None = None) -> str:
    """
    Genera data/N{n}C.csv con topología de anillo y retorna la ruta.

    Parámetros
    ----------
    n         : número de variables del sistema
    max_filas : si no es None, genera solo las primeras max_filas filas
    """
    num_total = 2 ** n
    num_filas = min(num_total, max_filas) if max_filas is not None else num_total
    truncado  = num_filas < num_total
    ruta      = os.path.join(DATA_DIR, f"N{n}C.csv")
    header    = ','.join(f"X{j}t+1" for j in range(n)) + '\n'

    sep = '-' * 60
    print(f"\n{sep}")
    if truncado:
        print(f"  N={n}  {num_filas:>12,} filas  [TRUNCADO]")
        print(f"         2^{n} = {num_total:,} filas totales -> inviable")
        print(f"         Se generan los primeros {num_filas:,} estados (2^{int(np.log2(num_filas))})")
    else:
        print(f"  N={n}  {num_filas:>12,} filas  (completo)")
    print(f"  Destino : {ruta}")
    print(sep)

    t0       = time.time()
    escritas = 0

    with open(ruta, 'wb') as f:
        f.write(header.encode('ascii'))
        while escritas < num_filas:
            fin    = min(escritas + CHUNK, num_filas)
            states = np.arange(escritas, fin, dtype=np.int64)
            chunk  = _tpm_anillo_chunk(n, states)
            _escribir_chunk(f, chunk)
            escritas = fin
            pct  = escritas / num_filas * 100
            dt   = time.time() - t0
            rate = escritas / max(dt, 1e-9)
            eta  = (num_filas - escritas) / max(rate, 1.0)
            print(f"    {escritas:>10,}/{num_filas:,}  {pct:5.1f}%  "
                  f"t={dt:5.1f}s  ETA={eta:4.0f}s", end='\r', flush=True)

    size_mb = os.path.getsize(ruta) / 1e6
    dt = time.time() - t0
    print(f"\n  OK  {size_mb:.1f} MB  generados en {dt:.1f}s  "
          f"({size_mb / max(dt, 1e-9):.1f} MB/s)")
    if truncado:
        print(f"  AVISO: Truncado: {num_filas:,} de {num_total:,} filas.")
        print(f"         System cargara num_estados = {num_filas:,} (via tpm.shape[0]).")
    return ruta


# ─────────────────────────────────────────────────────────────────────────────
# Verificación con System.desde_csv()
# ─────────────────────────────────────────────────────────────────────────────

def verificar(n: int, ruta: str) -> bool:
    """Carga el CSV con System.desde_csv() y comprueba consistencia básica."""
    from src.models.system import System

    estado = '0' * n
    print(f"\n  Verificando N={n}  ({os.path.basename(ruta)})...")
    t0      = time.time()
    sistema = System.desde_csv(ruta, estado)
    dt      = time.time() - t0

    dist    = sistema.distribucion_estado_inicial()
    filas   = sistema.tpm.shape[0]
    completo = (filas == 2 ** n)

    ok_n    = sistema.n == n
    ok_cols = sistema.tpm.shape[1] == n
    ok_sum  = abs(dist.sum() - 1.0) < 1e-8

    print(f"    system.n        = {sistema.n:<4}  {'OK' if ok_n else 'FALLO esperado ' + str(n)}")
    print(f"    tpm.shape       = ({filas:,}, {sistema.tpm.shape[1]})  "
          f"{'OK' if ok_cols else 'FALLO'}")
    print(f"    num_estados     = {sistema.num_estados:,}  "
          f"{'(2^' + str(n) + ', completo)' if completo else '(truncado, 2^' + str(n) + '=' + str(2**n) + ')'}")
    print(f"    dist.sum()      = {dist.sum():.8f}  {'OK' if ok_sum else 'FALLO'}")
    print(f"    tiempo carga    = {dt:.2f}s")

    ok = ok_n and ok_cols and ok_sum
    print(f"    ESTADO          : {'OK' if ok else 'FALLO'}")
    return ok


# ─────────────────────────────────────────────────────────────────────────────
# Punto de entrada
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  GeoMIP -- Generador de CSVs grandes (N=20, 22, 25)")
    print("  Topologia: anillo con voto de mayoria (determinista)")
    print("=" * 60)

    configs = [
        (20, None),       # completo: 2^20 = 1 048 576 filas, ~42 MB
        (22, None),       # completo: 2^22 = 4 194 304 filas, ~184 MB
        (25, None),       # completo: 2^25 = 33 554 432 filas, ~1.7 GB
    ]

    rutas = {}
    for n, max_f in configs:
        rutas[n] = generar(n, max_filas=max_f)

    print("\n" + "=" * 60)
    print("  VERIFICACION")
    print("=" * 60)

    resultados = {}
    for n, ruta in rutas.items():
        resultados[n] = verificar(n, ruta)

    print("\n" + "-" * 60)
    print("  Resumen:")
    for n, ok in resultados.items():
        size_mb = os.path.getsize(rutas[n]) / 1e6
        print(f"    N={n:>2}: {'OK' if ok else 'FALLO'}  ({size_mb:.1f} MB)")
    print("-" * 60)
    if all(resultados.values()):
        print("  Los 3 archivos generados y verificados correctamente.")
    else:
        print("  Alguna verificacion fallo -- revisar salida anterior.")
    print()
