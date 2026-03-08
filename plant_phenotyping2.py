"""
================================================================================
  SISTEMA DE FENOTIPADO VEGETAL — VERSIÓN TESIS FINAL (FONDO BLANCO)
  Optimizado para: Lenovo WEC01 | Altura: 50 cm | Factor: 126.55 px/cm2
================================================================================
"""
import cv2
import numpy as np
import pandas as pd
import plantcv.plantcv as pcv
from plantcv.plantcv import params as pcv_params
import os
import sys
import csv
from datetime import datetime
from pathlib import Path

# ── Configuración global ─────────────────────────────────────────────────────
pcv_params.debug = "none"
pcv_params.verbose = False

# ── Constantes y Umbrales (Ajuste Tesis Jorge Antonio) ───────────────────────
MARKER_REAL_AREA_CM2 = 9.0        
FACTOR_IDEAL_50CM    = 126.55     # Tu valor de calibración (px/cm2)

# Umbrales de Calidad (QC)
QC_MIN_BRIGHTNESS    = 60
QC_MAX_BRIGHTNESS    = 210
QC_MIN_SHARPNESS     = 30.0

# Parámetros de Segmentación (Lógica: Detectar lo que NO es Blanco)
UMBRAL_BLANCO        = 185        # Sensibilidad al fondo blanco
FILL_SIZE            = 250        # Limpieza de ruido

PLANT_LIST = ["N2.1", "N2.2", "N2.3", "N2.4", "N2.5", "N2.6",
              "C5.1", "C5.2", "C5.3", "C5.4", "C5.5", "C5.6",
              "S4.1", "S4.2", "S4.3", "S4.4", "S4.5", "S4.6", "Personalizado"]

# Colores UI
COLOR_OK, COLOR_WARN, COLOR_ERROR = (0, 210, 80), (0, 170, 255), (60, 60, 230)
COLOR_FOSFO, COLOR_GRID = (57, 255, 20), (100, 100, 100)

# ══════════════════════════════════════════════════════════════════════════════
#  FUNCIONES DE PROCESAMIENTO
# ══════════════════════════════════════════════════════════════════════════════

def verificar_calidad(frame):
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brillo = np.mean(gris)
    nitidez = cv2.Laplacian(gris, cv2.CV_64F).var()
    return brillo, nitidez

def segment_tomato_leaf(frame: np.ndarray) -> np.ndarray | None:
    """Lógica 'No Blanco': Segmenta por diferencia de luminosidad."""
    smooth = cv2.medianBlur(frame, 5)
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)
    l_channel, a, b = cv2.split(lab)
    
    # Ecualización CLAHE para que el fondo blanco sea uniforme ante los focos
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    l_eq = clahe.apply(l_channel)
    
    # Umbral Inverso: Lo que NO es brillante (blanco) se detecta como objeto
    _, mask = cv2.threshold(l_eq, UMBRAL_BLANCO, 255, cv2.THRESH_BINARY_INV)
    
    # Limpieza PlantCV
    mask = pcv.fill(bin_img=mask, size=FILL_SIZE)
    mask = pcv.fill_holes(bin_img=mask)
    return mask if mask.max() > 0 else None

def compute_brightness(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    return np.mean(lab[:,:,0])

def count_red_pixels(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    a = lab[:,:,1]
    return int(np.sum(a > 155))

# ══════════════════════════════════════════════════════════════════════════════
#  GUI Y OVERLAYS
# ══════════════════════════════════════════════════════════════════════════════

def apply_live_mask(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    mask = segment_tomato_leaf(frame)
    view = frame.copy()
    if mask is not None:
        overlay = np.zeros_like(frame); overlay[mask > 0] = COLOR_FOSFO
        cv2.addWeighted(view, 0.6, overlay, 0.4, 0, view)
        cv2.putText(view, "DETECCION ACTIVA (NO BLANCO)", (20, h-60), 1, 1.2, COLOR_FOSFO, 2)
    else:
        cv2.putText(view, "AVISO: FONDO DEMASIADO OSCURO", (20, h-60), 1, 1.2, COLOR_ERROR, 2)
    return view

def draw_calibration_grid(canvas, brightness, sharpness, red_px):
    h, w = canvas.shape[:2]
    for i in range(1, 3):
        cv2.line(canvas, (w//3*i, 0), (w//3*i, h), COLOR_GRID, 1)
        cv2.line(canvas, (0, h//3*i), (w, h//3*i), COLOR_GRID, 1)
    
    pts = {"CC":(w//2, h//2), "IS":(w//6, h//6), "II":(w//6, 5*h//6), "DS":(5*w//6, h//6), "DI":(5*w//6, 5*h//6)}
    for p, (cx, cy) in pts.items():
        cv2.line(canvas, (cx-15, cy), (cx+15, cy), COLOR_FOSFO, 2)
        cv2.line(canvas, (cx, cy-15), (cx, cy+15), COLOR_FOSFO, 2)
        cv2.putText(canvas, p, (cx+18, cy-10), 1, 0.6, COLOR_FOSFO, 1)

    col = COLOR_OK if sharpness > QC_MIN_SHARPNESS else COLOR_ERROR
    cv2.circle(canvas, (w-40, 40), 15, col, -1)
    cv2.putText(canvas, f"B: {int(brightness)} | N: {int(sharpness)} | RedPx: {red_px}", (20, 40), 1, 1.5, (0,255,255), 2)

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN PROGRAM
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # Setup de carpetas
    session_ts = datetime.now().strftime("%Y%m%d_%H%M")
    output_dir = Path(f"capturas/{session_ts}"); output_dir.mkdir(parents=True, exist_ok=True)

    # Iniciar Cámara y BLOQUEAR parámetros para evitar el "parpadeo" de los focos
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    if not cap.isOpened(): cap = cv2.VideoCapture(1)
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25) # Modo Manual
    cap.set(cv2.CAP_PROP_EXPOSURE, -6)        # Ajustado para fondo blanco brillante

    state = {"plant_id": None, "px_factor": 1/FACTOR_IDEAL_50CM, "show_mask": False, "mode": "normal", "capture_count": 0}
    WIN = "Integrador LAI - Tesis Jorge Antonio"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret: continue

        brillo, nitidez = verificar_calidad(frame)
        h, w = frame.shape[:2]

        if state["mode"] == "calibracion":
            view = frame.copy()
            draw_calibration_grid(view, brillo, nitidez, count_red_pixels(frame))
        elif state["show_mask"]:
            view = apply_live_mask(frame)
        else:
            view = frame.copy()
            # Guía de seguridad central
            cv2.circle(view, (w//2, h//2), int(h*0.35), (200, 200, 0), 1)
            msg = "ILUMINACION OPTIMA" if 60 < brillo < 210 else "AJUSTAR EXPOSICION"
            col = COLOR_OK if "OPTIMA" in msg else COLOR_ERROR
            cv2.putText(view, f"{msg} (B:{int(brillo)})", (20, h-100), 1, 1.2, col, 2)
            cv2.putText(view, f"ID Planta: {state['plant_id']}", (20, 40), 1, 1.5, (255,255,255), 2)

        cv2.imshow(WIN, view)
        key = cv2.waitKey(1) & 0xFF

        if key == 27: break # ESC
        elif key == ord('m'): state["show_mask"] = not state["show_mask"]
        elif key == ord('c'): state["mode"] = "calibracion" if state["mode"]=="normal" else "normal"
        elif key == ord('p'): 
            # (Aquí iría tu función show_plant_menu)
            state["plant_id"] = input("ID de Planta: ")
        elif key == 32: # SPACE
            if not state["plant_id"]: print("Selecciona planta!"); continue
            mask = segment_tomato_leaf(frame)
            if mask is not None:
                px_count = int(np.sum(mask > 0))
                area_cm2 = px_count * state["px_factor"]
                
                # Feedback visual de captura
                flash = frame.copy()
                cv2.putText(flash, f"CAPTURADO: {area_cm2:.2f} cm2", (w//4, h//2), 1, 3, COLOR_OK, 3)
                cv2.imshow(WIN, flash); cv2.waitKey(1000)
                
                # Lógica de guardado CSV (save_capture...)
                print(f"Planta {state['plant_id']} - Área: {area_cm2:.2f} cm2")

    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()