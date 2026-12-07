from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "raw" / "registros_velocidad_crudos.csv"
CLEAN_PATH = BASE_DIR / "data" / "processed" / "registros_velocidad_limpio.csv"
DOC_PATH = BASE_DIR / "data" / "docs_normativa" / "normativa_velocidad_colombia.txt"
MODEL_PATH = BASE_DIR / "models" / "modelo_riesgo_vial.joblib"

ZONAS = ["zona_escolar", "residencial", "urbana_general", "corredor_vial"]
TIPOS_VEHICULO = ["automovil", "motocicleta", "camion_bus"]
CLIMAS = ["seco", "lluvia", "neblina"]
FRANJAS = ["manana", "mediodia", "tarde", "noche"]

LIMITES_ZONA = {
    "zona_escolar": 30,
    "residencial": 30,
    "urbana_general": 50,
    "corredor_vial": 80,
}


def _etiqueta_riesgo(row: pd.Series) -> str:
    limite = LIMITES_ZONA[row["zona"]]
    exceso = row["velocidad_kmh"] - limite
    if exceso > 20 or (exceso > 10 and (row["clima"] != "seco" or row["reincidencia"] >= 2)):
        return "Critico"
    if exceso > 5 or (exceso > 0 and row["clima"] != "seco") or row["reincidencia"] >= 3:
        return "Medio"
    return "Bajo"


def preparar_datos(n_muestras: int = 800, seed: int = 42) -> pd.DataFrame:
    BASE_DIR.joinpath("data/raw").mkdir(parents=True, exist_ok=True)
    BASE_DIR.joinpath("data/processed").mkdir(parents=True, exist_ok=True)

    if not RAW_PATH.exists():
        rng = np.random.default_rng(seed)
        zonas = rng.choice(ZONAS, size=n_muestras)
        vehiculos = rng.choice(TIPOS_VEHICULO, size=n_muestras, p=[0.45, 0.35, 0.20])
        climas = rng.choice(CLIMAS, size=n_muestras, p=[0.70, 0.22, 0.08])
        franjas = rng.choice(FRANJAS, size=n_muestras)
        reincidencia = rng.integers(0, 5, size=n_muestras)

        bases = np.array([LIMITES_ZONA[z] for z in zonas])
        velocidades = np.clip(bases + rng.normal(loc=4.0, scale=14.0, size=n_muestras), 12, 125).round(1)

        df_raw = pd.DataFrame({
            "tramo": [f"TRAMO-{i % 12 + 1:02d}" for i in range(n_muestras)],
            "zona": zonas,
            "tipo_vehiculo": vehiculos,
            "clima": climas,
            "franja_horaria": franjas,
            "reincidencia": reincidencia,
            "velocidad_kmh": velocidades,
        })
        df_raw.loc[::45, "clima"] = np.nan
        df_raw = pd.concat([df_raw, df_raw.iloc[:10]], ignore_index=True)
        df_raw.to_csv(RAW_PATH, index=False)
    else:
        df_raw = pd.read_csv(RAW_PATH)

    df = df_raw.drop_duplicates().copy()
    df["clima"] = df["clima"].fillna("seco")
    df["velocidad_kmh"] = pd.to_numeric(df["velocidad_kmh"], errors="coerce")
    df["reincidencia"] = pd.to_numeric(df["reincidencia"], errors="coerce").fillna(0).astype(int)
    df = df.dropna(subset=["velocidad_kmh", "zona", "tipo_vehiculo", "franja_horaria"])
    df = df[(df["velocidad_kmh"] > 0) & (df["velocidad_kmh"] <= 200)]

    df["limite_kmh"] = df["zona"].map(LIMITES_ZONA)
    df["exceso_kmh"] = (df["velocidad_kmh"] - df["limite_kmh"]).round(1)
    df["nivel_riesgo"] = df.apply(_etiqueta_riesgo, axis=1)

    df.to_csv(CLEAN_PATH, index=False)
    return df


def entrenar_modelo() -> dict:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = preparar_datos()

    features_cat = ["zona", "tipo_vehiculo", "clima", "franja_horaria"]
    features_num = ["velocidad_kmh", "limite_kmh", "exceso_kmh", "reincidencia"]

    X_cat = pd.get_dummies(df[features_cat], drop_first=False)
    X = pd.concat([df[features_num], X_cat], axis=1)
    y = df["nivel_riesgo"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=150, random_state=42, max_depth=10)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    metricas = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "reporte": classification_report(y_test, y_pred, output_dict=False),
        "columnas": list(X.columns),
    }

    joblib.dump({"model": clf, "meta": metricas}, MODEL_PATH)
    return metricas


def cargar_modelo() -> dict:
    if not MODEL_PATH.exists():
        entrenar_modelo()
    return joblib.load(MODEL_PATH)


def predecir_riesgo(
    tramo: str,
    zona: str,
    tipo_vehiculo: str,
    clima: str,
    franja_horaria: str,
    reincidencia: int,
    velocidad_kmh: float,
) -> dict:
    bundle = cargar_modelo()
    clf = bundle["model"]
    columnas = bundle["meta"]["columnas"]

    limite = LIMITES_ZONA[zona]
    exceso = round(float(velocidad_kmh) - limite, 1)

    fila = pd.DataFrame([{
        "velocidad_kmh": float(velocidad_kmh),
        "limite_kmh": limite,
        "exceso_kmh": exceso,
        "reincidencia": int(reincidencia),
        "zona": zona,
        "tipo_vehiculo": tipo_vehiculo,
        "clima": clima,
        "franja_horaria": franja_horaria,
    }])

    X_cat = pd.get_dummies(fila[["zona", "tipo_vehiculo", "clima", "franja_horaria"]], drop_first=False)
    X_num = fila[["velocidad_kmh", "limite_kmh", "exceso_kmh", "reincidencia"]]
    X_in = pd.concat([X_num, X_cat], axis=1).reindex(columns=columnas, fill_value=0)

    pred = str(clf.predict(X_in)[0])
    probs = clf.predict_proba(X_in)[0]
    prob_dict = {str(c): round(float(p), 3) for c, p in zip(clf.classes_, probs)}

    return {
        "tramo": tramo,
        "limite_kmh": limite,
        "exceso_kmh": exceso,
        "nivel_riesgo": pred,
        "probabilidades": prob_dict,
    }


def recuperar_normativa(consulta: str, top_k: int = 2) -> list[str]:
    texto = DOC_PATH.read_text(encoding="utf-8") if DOC_PATH.exists() else ""
    chunks = [line.strip() for line in texto.splitlines() if line.strip() and not line.strip().endswith(":")]
    if not chunks:
        return ["No hay fragmentos normativos cargados."]

    vectorizer = TfidfVectorizer()
    matriz = vectorizer.fit_transform(chunks + [consulta])
    similitudes = cosine_similarity(matriz[-1], matriz[:-1])[0]
    indices = np.argsort(similitudes)[::-1][:top_k]
    return [chunks[i] for i in indices if similitudes[i] > 0] or chunks[:top_k]


def agente_alerta_vial(evento: dict) -> dict:
    riesgo = evento.get("nivel_riesgo", "Medio")
    exceso = evento.get("exceso_kmh", 0.0)
    velocidad = evento.get("velocidad_kmh", evento.get("velocidad", 0.0))
    zona = evento.get("zona", evento.get("zona_vial", "general"))
    clima = evento.get("clima", evento.get("condicion_climatica", "seco"))

    query_rag = f"velocidad {velocidad} km/h zona {zona} clima {clima}"
    fragmentos_rag = recuperar_normativa(query_rag, top_k=2)
    if riesgo == "Critico":
        accion = "Emitir ALERTA CRÍTICA inmediata al centro de control, registrar evidencia del tramo y priorizar verificación en vía."
    elif riesgo == "Medio":
        accion = "Generar ALERTA PREVENTIVA, registrar reincidencia/condición de vía y notificar al supervisor del turno."
    else:
        accion = "Registro normal sin novedad crítica; mantener monitoreo preventivo estándar."
        tramo = evento.get("tramo", evento.get("tramo_vial", "TRAMO-01"))
        limite = evento.get("limite_kmh", evento.get("velocidad_maxima", 50.0))
        zona = evento.get("zona", evento.get("zona_vial", "general"))
    return {
        "alerta_activa": riesgo in ("Medio", "Critico"),
        "accion_recomendada": accion,
        "resumen_incidente": (
                f"[{riesgo.upper()}] {tramo} ({zona}): "
                f"{velocidad} km/h vs límite {limite} km/h (exceso: {exceso:+.1f} km/h)."
            ),
        
        "fundamento_rag": fragmentos_rag,
    }