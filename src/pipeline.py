from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import numpy as np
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


def cargar_normativa(ruta_archivo: str | Path = "data/normativa_velocidad_colombia.txt") -> list[str]:
    """Carga fragmentos normativos desde archivo si existe; si no, usa la base normativa."""
    ruta = Path(ruta_archivo)
    if not ruta.is_absolute():
        base_dir = Path(__file__).resolve().parent.parent
        candidata = base_dir / ruta
        if candidata.exists():
            ruta = candidata

    if ruta.exists() and ruta.is_file():
        contenido = ruta.read_text(encoding="utf-8", errors="ignore").strip()
        if contenido:
            bloques = [b.strip() for b in re.split(r"\n\s*\n+", contenido) if b.strip()]
            if bloques:
                return bloques
            lineas = [ln.strip() for ln in contenido.splitlines() if ln.strip()]
            if lineas:
                return lineas

    return list(NORMATIVA_BASE)


def recuperar_normativa(
    consulta: str,
    top_k: int = 2,
    chunks: list[str] | None = None,
) -> list[str]:
    """Recupera los fragmentos normativos más relevantes usando TF-IDF y similitud coseno."""
    fuente = chunks if chunks else cargar_normativa()
    if not fuente:
        return []

    k = max(1, min(int(top_k), len(fuente)))
    texto_consulta = (consulta or "").strip()
    if not texto_consulta:
        return fuente[:k]

    corpus = list(fuente) + [texto_consulta]
    vectorizador = TfidfVectorizer(lowercase=True)
    matriz = vectorizador.fit_transform(corpus)
    similitudes = cosine_similarity(matriz[-1], matriz[:-1])[0]
    indices = np.argsort(similitudes)[::-1][:k]

    resultados = [fuente[i] for i in indices if similitudes[i] > 0]
    return resultados or fuente[:k]


def obtener_limite_velocidad(zona: str) -> float:
    """Obtiene el límite de velocidad de referencia (km/h) según la zona vial."""
    clave = (zona or "general").strip().lower()
    return LIMITES_COLOMBIA_KMH.get(clave, 50.0)


def evaluar_riesgo_velocidad(datos: dict[str, Any]) -> dict[str, Any]:
    """Calcula límite, exceso de velocidad y nivel de riesgo ('Bajo', 'Medio' o 'Critico')."""
    datos_seguros = datos if isinstance(datos, dict) else {}

    tramo = str(datos_seguros.get("tramo", datos_seguros.get("tramo_vial", "TRAMO-01")) or "TRAMO-01")
    zona = str(datos_seguros.get("zona", datos_seguros.get("zona_vial", "general")) or "general")
    clima = str(datos_seguros.get("clima", datos_seguros.get("condicion_climatica", "seco")) or "seco")
    velocidad = float(datos_seguros.get("velocidad_kmh", datos_seguros.get("velocidad", 0.0)) or 0.0)
    vehiculo = str(datos_seguros.get("tipo_vehiculo", datos_seguros.get("vehiculo", "automovil")) or "automovil")
    franja = str(datos_seguros.get("franja_horaria", "manana") or "manana")
    reincidencia = int(float(datos_seguros.get("reincidencia", 0) or 0))

    limite_defecto = obtener_limite_velocidad(zona)
    limite = float(datos_seguros.get("limite_kmh", limite_defecto) or limite_defecto)
    exceso = round(velocidad - limite, 1)

    puntaje = 0
    if exceso > 20:
        puntaje += 3
    elif exceso > 10:
        puntaje += 2
    elif exceso > 0:
        puntaje += 1

    if clima.strip().lower() in ("lluvia", "lluvioso", "humedo", "húmedo", "niebla"):
        puntaje += 1

    if reincidencia >= 3:
        puntaje += 2
    elif reincidencia >= 1:
        puntaje += 1

    if puntaje >= 4 or exceso >= 25:
        nivel_riesgo = "Critico"
    elif puntaje >= 2 or exceso > 0:
        nivel_riesgo = "Medio"
    else:
        nivel_riesgo = "Bajo"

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
        "nivel_riesgo": nivel_riesgo,
    }


def agente_alerta_vial(evento: dict[str, Any]) -> dict[str, Any]:
    """Genera la alerta operativa, el resumen del incidente y el fundamento normativo RAG."""
    evento_seguro = evento if isinstance(evento, dict) else {}

    riesgo = str(evento_seguro.get("nivel_riesgo", "Medio") or "Medio")
    exceso = float(evento_seguro.get("exceso_kmh", 0.0) or 0.0)
    velocidad = float(
        evento_seguro.get("velocidad_kmh", evento_seguro.get("velocidad", 0.0)) or 0.0
    )
    zona = str(
        evento_seguro.get("zona", evento_seguro.get("zona_vial", "general")) or "general"
    )
    clima = str(
        evento_seguro.get("clima", evento_seguro.get("condicion_climatica", "seco")) or "seco"
    )
    tramo = str(
        evento_seguro.get("tramo", evento_seguro.get("tramo_vial", "TRAMO-01")) or "TRAMO-01"
    )
    limite = float(
        evento_seguro.get("limite_kmh", evento_seguro.get("velocidad_maxima", 50.0)) or 50.0
    )

    query_rag = f"velocidad {velocidad} km/h zona {zona} clima {clima}"
    fragmentos_rag = recuperar_normativa(query_rag, top_k=2)

    if riesgo == "Critico":
        accion = (
            "Emitir ALERTA CRÍTICA inmediata al centro de control, registrar evidencia del tramo "
            "y priorizar verificación operativa urgente."
        )
    elif riesgo == "Medio":
        accion = (
            "Generar ALERTA PREVENTIVA, registrar reincidencia/condición de vía y notificar al "
            "supervisor del sector."
        )
    else:
        accion = "Registro normal sin novedad crítica; mantener monitoreo preventivo estándar."

    return {
        "alerta_activa": riesgo in ("Medio", "Critico"),
        "accion_recomendada": accion,
        "resumen_incidente": (
            f"[{riesgo.upper()}] {tramo} ({zona}): "
            f"{velocidad} km/h vs límite {limite} km/h (exceso: {exceso:+.1f} km/h)."
        ),
        "fundamento_rag": fragmentos_rag,
    }