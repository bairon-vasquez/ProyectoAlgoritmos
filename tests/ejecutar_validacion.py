"""
Ejecuta validación formal de KGeoMIP y KQNodes contra casos de referencia.

Flujo:
    1. Carga tests/casos_referencia.json  (generado por generar_casos_prueba.py)
    2. Para cada caso: construye subsistema → ejecuta estrategia → compara con ref
    3. Calcula métricas §5.2.2: tasa_acierto, E_rel, distancia Jaccard,
       speedup y mem_peak_mb
    4. Imprime reporte comparativo y guarda:
         results/reporte_validacion_kgeomip.json
         results/reporte_validacion_kqnodes.json

Uso:
    python tests/ejecutar_validacion.py                    (ambas estrategias)
    python tests/ejecutar_validacion.py --verbose          (detalle por caso)
    python tests/ejecutar_validacion.py --estrategia geomip
    python tests/ejecutar_validacion.py --estrategia qnodes
    python tests/ejecutar_validacion.py --estrategia geomip --verbose
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json

from src.models.system import System
from src.controllers.strategies.geometric import KGeoMIP
from src.controllers.strategies.qnodes import KQNodes
from src.utils.validation import (
    validar_caso,
    reporte_validacion,
    guardar_reporte_json,
    biparticiones_equivalentes,
)


# ─────────────────────────────────────────────────────────────────────────────
# Carga de casos
# ─────────────────────────────────────────────────────────────────────────────

def cargar_casos(ruta: str) -> list:
    """Carga y filtra los casos válidos del archivo JSON de referencia."""
    if not os.path.exists(ruta):
        print(f"\n  Archivo no encontrado: {ruta}")
        print("  Genera primero los casos con: python tests/generar_casos_prueba.py")
        return []

    with open(ruta, encoding='utf-8') as f:
        datos = json.load(f)

    todos   = datos.get('casos', [])
    validos = [c for c in todos if 'referencia' in c and 'error' not in c]

    print(f"\n  Casos de referencia cargados : {len(validos)} / {len(todos)}")
    print(f"  Metodo de referencia          : {datos.get('metodo_ref', 'N/A')}\n")
    return validos


# ─────────────────────────────────────────────────────────────────────────────
# Ejecución genérica (usada por ambas estrategias)
# ─────────────────────────────────────────────────────────────────────────────

def _ejecutar_estrategia(casos: list, estrategia_cls, nombre: str,
                         verbose: bool = False) -> list:
    """
    Ejecuta estrategia_cls sobre cada caso y recopila métricas.

    Para KQNodes extrae el resultado k=2 (exhaustivo) antes de comparar,
    ya que aplicar_estrategia() retorna el mejor global entre k=2..5.
    """
    resultados = []

    for i, caso in enumerate(casos, 1):
        csv       = caso['csv']
        estado    = caso['estado']
        alcance   = caso['alcance']
        mecanismo = caso['mecanismo']
        n_sub     = caso['n_sub']
        ref       = caso['referencia']

        phi_ref = ref['phi_raw']
        bp_ref  = ref['biparticion']
        t_ref   = ref.get('tiempo_s', 0.0)

        etiqueta = f"[{i:02d}/{len(casos)}] alc={alcance} mec={mecanismo} n={n_sub}"

        if not os.path.exists(csv):
            print(f"  {etiqueta}  OMITIDO (CSV ausente)")
            continue

        try:
            sistema_completo = System.desde_csv(csv, estado)
            subsistema = sistema_completo.construir_subsistema(
                list(alcance), list(mecanismo)
            )

            # KQNodes necesita un wrapper que exponga solo el resultado k=2
            # para que validar_caso() compare contra la referencia correcta.
            cls_para_validar = estrategia_cls
            if estrategia_cls is KQNodes:
                cls_para_validar = _KQNodesK2Wrapper

            r = validar_caso(
                sistema        = subsistema,
                estrategia_cls = cls_para_validar,
                phi_ref_raw    = phi_ref,
                bp_ref         = bp_ref,
                n              = n_sub,
                tiempo_ref_s   = t_ref,
            )
            resultados.append(r)

            if verbose:
                estado_str = "OK " if r['acierto_exacto'] else "NOK"
                print(f"  {etiqueta}  {estado_str} | "
                      f"phi={r['phi_test_raw']:.5f} "
                      f"ref={phi_ref:.5f} | "
                      f"E_rel={r['e_rel']*100:.1f}% | "
                      f"J={r['jaccard_dist']:.3f} | "
                      f"t={r['tiempo_s']:.3f}s | "
                      f"mem={r['mem_peak_mb']:.1f}MB | "
                      f"sp={r['speedup']:.1f}x")
            else:
                estado_str = "OK" if r['acierto_exacto'] else f"E_rel={r['e_rel']*100:.0f}%"
                print(f"  {etiqueta}  {estado_str}")

        except Exception as exc:
            print(f"  {etiqueta}  ERROR: {exc}")

    return resultados


class _KQNodesK2Wrapper:
    """
    Adaptador que expone el resultado k=2 de KQNodes con la misma API
    que KGeoMIP (para que validar_caso() compare los valores correctos).

    KQNodes.aplicar_estrategia() devuelve el mejor resultado global entre
    k=2..5. Para la comparación de bipartición óptima contra la referencia
    (que es exhaustiva k=2) se debe usar únicamente el resultado k=2.
    """

    def __init__(self, sistema):
        self._inner = KQNodes(sistema)

    def aplicar_estrategia(self) -> dict:
        resultado_global = self._inner.aplicar_estrategia()
        res_k2 = resultado_global.get('resultados_por_k', {}).get(2, resultado_global)

        phi_norm = float(res_k2.get('phi', float('inf')))
        n        = self._inner.n
        phi_raw  = float(res_k2.get('phi_raw', phi_norm * n))

        return {
            'biparticion': res_k2.get('biparticion'),
            'phi':         phi_raw,
            'phi_raw':     phi_raw,
            'tiempo':      resultado_global.get('tiempo', 0.0),
            'dist_orig':   resultado_global.get('dist_orig'),
            'dist_part':   resultado_global.get('dist_part'),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Funciones públicas de validación
# ─────────────────────────────────────────────────────────────────────────────

def ejecutar_validacion(casos: list, verbose: bool = False) -> list:
    """Valida KGeoMIP sobre los casos de referencia."""
    return _ejecutar_estrategia(casos, KGeoMIP, "KGeoMIP", verbose)


def ejecutar_validacion_qnodes(casos: list, verbose: bool = False) -> list:
    """
    Valida KQNodes (resultado k=2 exhaustivo) sobre los mismos casos
    de referencia que usa KGeoMIP.

    Para n <= 20: KQNodes evalúa todos los S(n,2) = 2^(n-1)-1 pares,
    garantizando la bipartición óptima exacta (equivalente funcional de
    PyPhi para el problema de bipartición definido en el documento).
    """
    return _ejecutar_estrategia(casos, KQNodes, "KQNodes", verbose)


# ─────────────────────────────────────────────────────────────────────────────
# Resumen comparativo
# ─────────────────────────────────────────────────────────────────────────────

def _imprimir_comparativo(rep_geo: dict, rep_qn: dict) -> None:
    """Imprime tabla comparativa KGeoMIP vs KQNodes."""
    sep = "=" * 62
    print(f"\n{sep}")
    print("  COMPARATIVA  KGeoMIP  vs  KQNodes (k=2 exhaustivo)")
    print(sep)

    metricas = [
        ("Casos evaluados",   "casos_evaluados",      "{:d}",    None),
        ("Tasa acierto",      "tasa_acierto",         "{:.1%}",  None),
        ("E_rel promedio",    "e_rel_promedio",        "{:.3%}",  None),
        ("Jaccard dist.",     "jaccard_dist_promedio", "{:.4f}",  None),
        ("Tiempo prom. (s)",  "tiempo_promedio_s",     "{:.4f}",  "s"),
        ("Speedup prom.",     "speedup_promedio",      "{:.2f}",  "x"),
        ("Mem peak prom.",    "mem_peak_mb_promedio",  "{:.2f}",  "MB"),
        ("Nivel calidad",     "nivel_calidad",         "{}",      None),
    ]

    print(f"  {'Metrica':<22} {'KGeoMIP':>14} {'KQNodes':>14}")
    print(f"  {'-'*22} {'-'*14} {'-'*14}")
    for label, key, fmt, unit in metricas:
        v_geo = rep_geo.get(key, 'N/A')
        v_qn  = rep_qn.get(key, 'N/A')
        try:
            s_geo = fmt.format(v_geo) + (f" {unit}" if unit else "")
            s_qn  = fmt.format(v_qn)  + (f" {unit}" if unit else "")
        except (ValueError, TypeError):
            s_geo, s_qn = str(v_geo), str(v_qn)
        print(f"  {label:<22} {s_geo:>14} {s_qn:>14}")

    # Conclusión de speedup
    t_geo = rep_geo.get('tiempo_promedio_s', 0)
    t_qn  = rep_qn.get('tiempo_promedio_s', 0)
    if t_geo > 0 and t_qn > 0:
        ratio = t_qn / t_geo
        if ratio > 1.0:
            conclusion = f"KGeoMIP es {ratio:.1f}x mas rapido que KQNodes"
        elif ratio < 1.0:
            conclusion = f"KQNodes es {1/ratio:.1f}x mas rapido que KGeoMIP"
        else:
            conclusion = "Ambos tienen el mismo tiempo promedio"
        print(f"\n  Velocidad: {conclusion}")
    print(sep)


# ─────────────────────────────────────────────────────────────────────────────
# Punto de entrada
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    verbose    = '--verbose' in sys.argv or '-v' in sys.argv
    estrategia = None
    if '--estrategia' in sys.argv:
        idx = sys.argv.index('--estrategia')
        if idx + 1 < len(sys.argv):
            estrategia = sys.argv[idx + 1].lower()

    ruta_casos = os.path.join(os.path.dirname(__file__), 'casos_referencia.json')
    casos      = cargar_casos(ruta_casos)
    if not casos:
        return

    resultados_geo = None
    resultados_qn  = None

    correr_geo = estrategia in (None, 'geomip')
    correr_qn  = estrategia in (None, 'qnodes')

    # ── KGeoMIP ──────────────────────────────────────────────────────────────
    if correr_geo:
        print(f"{'='*62}")
        print(f"  Validando KGeoMIP en {len(casos)} casos")
        print(f"{'='*62}\n")
        resultados_geo = ejecutar_validacion(casos, verbose=verbose)

        if resultados_geo:
            rep_geo = reporte_validacion(resultados_geo, nombre_estrategia="KGeoMIP")
            guardar_reporte_json(
                rep_geo,
                os.path.join(
                    os.path.dirname(os.path.dirname(__file__)),
                    'results', 'reporte_validacion_kgeomip.json',
                ),
            )
        else:
            rep_geo = {}
            print("\n  Sin resultados KGeoMIP.")

    # ── KQNodes ──────────────────────────────────────────────────────────────
    if correr_qn:
        print(f"\n{'='*62}")
        print(f"  Validando KQNodes (k=2 exhaustivo) en {len(casos)} casos")
        print(f"{'='*62}\n")
        resultados_qn = ejecutar_validacion_qnodes(casos, verbose=verbose)

        if resultados_qn:
            rep_qn = reporte_validacion(resultados_qn, nombre_estrategia="KQNodes-k2")
            guardar_reporte_json(
                rep_qn,
                os.path.join(
                    os.path.dirname(os.path.dirname(__file__)),
                    'results', 'reporte_validacion_kqnodes.json',
                ),
            )
        else:
            rep_qn = {}
            print("\n  Sin resultados KQNodes.")

    # ── Comparativa (solo si corrieron ambas) ─────────────────────────────
    if correr_geo and correr_qn and resultados_geo and resultados_qn:
        _imprimir_comparativo(rep_geo, rep_qn)

    # Mantener compatibilidad: también guardar con el nombre original
    if correr_geo and resultados_geo:
        guardar_reporte_json(
            rep_geo,
            os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                'results', 'reporte_validacion.json',
            ),
        )


if __name__ == '__main__':
    main()
