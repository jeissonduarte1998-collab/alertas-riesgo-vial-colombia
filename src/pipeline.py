from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


LIMITES_COLOMBIA_KMH: dict[str, float] = {
    "zona_escolar": 30.0,
    "residencial": 30.0,
    "urbana": 50.0,
    "carretera": 90.0,
    "doble_calzada": 120.0,
    "general": 50.0,
}

NORMATIVA_BASE: list[str] = [
    "Ley 769 de 2002 (Código Nacional de Tránsito) y Ley 2251 de 2022: en vías urbanas y municipales el límite general de velocidad es de 50 km/h, salvo señalización menor.",
    "En zonas escolares, residenciales y hospitalarias de Colombia la velocidad máxima permitida es de 30 km/h para proteger peatones, niños y adultos mayores.",
    "En carreteras nacionales y departamentales el límite de referencia es de 90 km/h y en vías de doble calzada sin peajes/restricciones especiales puede alcanzar hasta 120 km/h según señalización.",
    "Condiciones climáticas adversas como lluvia o calzada húmeda exigen reducir la velocidad y aumentar la distancia de seguridad incluso si no se supera el límite máximo teórico.",
    "La reincidencia del conductor o vehículo y el exceso sostenido sobre el límite incrementan el riesgo vial y justifican acciones preventivas o críticas inmediatas.",
]

_MODELO_CACHE: RandomForestClassifier | None = None


def obtener_limite_velocidad(zona: str) -> float:
    clave = str(zona or "general").strip().lower()
    return LIMITES_COLOMBIA_KMH.get(clave, 50.0)


def _clasificar_riesgo(exceso: float, clima: str, reincidencia: int) -> str:
    puntaje = 0
    if exceso > 20:
        puntaje += 3
    elif exceso > 10:
        puntaje += 2
    elif exceso > 0:
        puntaje += 1

    if str(clima or "").strip().lower() in ("lluvia", "lluvioso", "humedo", "húmedo", "niebla"):
        puntaje += 1

    if reincidencia >= 3:
        puntaje += 2
    elif reincidencia >= 1:
        puntaje += 1

    if puntaje >= 4 or exceso >= 25:
        return "Critico"
    if puntaje >= 2 or exceso > 0:
        return "Medio"
    return "Bajo"


def preparar_datos(n_muestras: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    zonas = ["zona_escolar", "residencial", "urbana", "carretera", "doble_calzada"]
    climas = ["seco", "lluvia", "niebla"]
    vehiculos = ["automovil", "motocicleta", "bus", "camion"]
    franjas = ["manana", "tarde", "noche", "madrugada"]

    filas: list[dict[str, Any]] = []
    for idx in range(n_muestras):
        zona = str(rng.choice(zonas))
        clima = str(rng.choice(climas, p=[0.65, 0.25, 0.10]))
        vehiculo = str(rng.choice(vehiculos))
        franja = str(rng.choice(franjas))
        limite = obtener_limite_velocidad(zona)
        velocidad = float(np.clip(rng.normal(loc=limite + 5.0, scale=18.0), 15.0, 150.0))
        exceso = round(velocidad - limite, 1)
        reincidencia = int(rng.integers(0, 4))
        riesgo = _clasificar_riesgo(exceso, clima, reincidencia)
        filas.append(
            {
                "tramo": f"TRAMO-{(idx % 12) + 1:02d}",
                "zona": zona,
                "clima": clima,
                "velocidad_kmh": round(velocidad, 1),
                "limite_kmh": limite,
                "exceso_kmh": exceso,
                "tipo_vehiculo": vehiculo,
                "franja_horaria": franja,
                "reincidencia": reincidencia,
                "nivel_riesgo": riesgo,
            }
        )
    return pd.DataFrame(filas)


def _features_desde_df(df: pd.DataFrame) -> np.ndarray:
    zona_map = {k: i for i, k in enumerate(LIMITES_COLOMBIA_KMH.keys())}
    clima_map = {"seco": 0, "lluvia": 1, "lluvioso": 1, "humedo": 1, "húmedo": 1, "niebla": 2}
    veh_map = {"automovil": 0, "motocicleta": 1, "bus": 2, "camion": 3}
    franja_map = {"manana": 0, "tarde": 1, "noche": 2, "madrugada": 3}

    x_cols = []
    for _, row in df.iterrows():
        z = zona_map.get(str(row.get("zona", "general")).lower(), 5)
        c = clima_map.get(str(row.get("clima", "seco")).lower(), 0)
        v = veh_map.get(str(row.get("tipo_vehiculo", "automovil")).lower(), 0)
        f = franja_map.get(str(row.get("franja_horaria", "manana")).lower(), 0)
        vel = float(row.get("velocidad_kmh", 0.0) or 0.0)
        lim = float(row.get("limite_kmh", obtener_limite_velocidad(str(row.get("zona", "general")))) or 50.0)
        exc = float(row.get("exceso_kmh", vel - lim) or 0.0)
        rei = float(row.get("reincidencia", 0) or 0.0)
        x_cols.append([vel, lim, exc, rei, z, c, v, f])
    return np.array(x_cols, dtype=float)


def entrenar_modelo(df: pd.DataFrame | None = None) -> RandomForestClassifier:
    global _MODELO_CACHE
    datos = df if isinstance(df, pd.DataFrame) and not df.empty else preparar_datos()
    x_train = _features_desde_df(datos)
    y_train = datos["nivel_riesgo"].astype(str).tolist()
    modelo = RandomForestClassifier(n_estimators=60, random_state=42)
    modelo.fit(x_train, y_train)
    _MODELO_CACHE = modelo
    return modelo


def cargar_modelo() -> RandomForestClassifier:
    global _MODELO_CACHE
    if _MODELO_CACHE is None:
        return entrenar_modelo()
    return _MODELO_CACHE


def predecir_riesgo(
    entrada: dict[str, Any] | None = None,
    modelo: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    ev: dict[str, Any] = {}
    if isinstance(entrada, dict):
        ev.update(entrada)
    elif entrada is not None and modelo is None:
        modelo = entrada
    ev.update(kwargs)

    tramo = str(ev.get("tramo", ev.get("tramo_vial", "TRAMO-01")) or "TRAMO-01")
    zona = str(ev.get("zona", ev.get("zona_vial", "general")) or "general")
    clima = str(
        ev.get("clima", ev.get("condicion_climatica", ev.get("condicion", "seco"))) or "seco"
    )
    velocidad = float(
        ev.get("velocidad_kmh", ev.get("velocidad", ev.get("velocidad_registrada", 0.0))) or 0.0
    )
    vehiculo = str(
        ev.get("tipo_vehiculo", ev.get("vehiculo", "automovil")) or "automovil"
    )
    franja = str(ev.get("franja_horaria", ev.get("franja", "manana")) or "manana")
    reincidencia = int(
        float(ev.get("reincidencia", ev.get("reincidencia_conductor", 0)) or 0)
    )

    limite_base = obtener_limite_velocidad(zona)
    limite = float(ev.get("limite_kmh", ev.get("limite", limite_base)) or limite_base)
    exceso = round(velocidad - limite, 1)
    riesgo_regla = _clasificar_riesgo(exceso, clima, reincidencia)

    try:
        clf = modelo if modelo is not None else cargar_modelo()
        df_unica = pd.DataFrame(
            [
                {
                    "zona": zona,
                    "clima": clima,
                    "velocidad_kmh": velocidad,
                    "limite_kmh": limite,
                    "exceso_kmh": exceso,
                    "tipo_vehiculo": vehiculo,
                    "franja_horaria": franja,
                    "reincidencia": reincidencia,
                }
            ]
        )
        pred_ml = str(clf.predict(_features_desde_df(df_unica))[0])
        orden = {"Bajo": 0, "Medio": 1, "Critico": 2}
        riesgo = pred_ml if orden.get(pred_ml, 0) >= orden.get(riesgo_regla, 0) else riesgo_regla
    except Exception:
        riesgo = riesgo_regla

    return {
        "tramo": tramo,
        "zona": zona,
        "clima": clima,
        "velocidad_kmh": velocidad,
        "limite_kmh": limite,
        "exceso_kmh": exceso,
        "tipo_vehiculo": vehiculo,
        "franja_horaria": franja,
        "reincidencia": reincidencia,
        "nivel_riesgo": riesgo,
    }