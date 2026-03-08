"""
================================================================================
  SISTEMA DE FENOTIPADO VEGETAL AVANZADO — LAI Phenotyping Tool
  Desarrollado para: Tesis ME — Análisis de Área Foliar en Jitomate
  Requiere: OpenCV, PlantCV v4.x, NumPy, Pandas
================================================================================

CONTROLES:
  [P]     → Seleccionar planta
  [C]     → Modo calibración (grid 3×3 + métricas)
  [SPACE] → Capturar y medir hoja
  [M]     → Alternar vista de máscara en tiempo real
  [B]     → Ver última captura
  [ESC]   → Salir y guardar CSVs
================================================================================
"""
#powershell -ExecutionPolicy Bypass -File .\venv\Scripts\Activate.ps1

# ── Importaciones ────────────────────────────────────────────────────────────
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

# ── Configuración global de PlantCV ──────────────────────────────────────────
pcv_params.debug  = "none"
pcv_params.verbose = False

# ── Constantes de calibración ────────────────────────────────────────────────
MARKER_REAL_AREA_CM2 = 9.0        # Área real del marcador (3×3 cm)

# ── Umbrales de Control de Calidad ───────────────────────────────────────────
QC_MIN_BRIGHTNESS    = 40
QC_MAX_BRIGHTNESS    = 220
QC_MIN_SHARPNESS     = 80.0

# ── Parámetros de segmentación ───────────────────────────────────────────────
GREEN_A_THRESHOLD    = 120
MEDIAN_BLUR_KSIZE    = 5
FILL_SIZE            = 150

# ── Lista fija de plantas ─────────────────────────────────────────────────────
PLANT_LIST = [
    "N2.1", "N2.2", "N2.3", "N2.4", "N2.5", "N2.6",
    "C5.1", "C5.2", "C5.3", "C5.4", "C5.5", "C5.6",
    "S4.1", "S4.2", "S4.3", "S4.4", "S4.5", "S4.6",
    "Personalizado",
]

# ── Colores UI (BGR) ─────────────────────────────────────────────────────────
COLOR_OK     = (0,   210,  80)
COLOR_WARN   = (0,   170, 255)
COLOR_ERROR  = (60,   60, 230)
COLOR_INFO   = (230, 180,  30)
COLOR_WHITE  = (255, 255, 255)
COLOR_BLACK  = (0,     0,   0)
COLOR_CIRCLE = (200, 200,   0)
COLOR_GRID   = (180, 180, 180)
COLOR_CROSS  = (255,  60, 200)   # Magenta brillante — visible en cualquier fondo


# ══════════════════════════════════════════════════════════════════════════════
#  FUNCIONES AUXILIARES
# ══════════════════════════════════════════════════════════════════════════════

def compute_sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_brightness(lab_img: np.ndarray) -> float:
    return float(lab_img[:, :, 0].mean())


def count_red_pixels(frame: np.ndarray) -> int:
    """Cuenta píxeles rojos usando canal 'a' del espacio LAB."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    a   = lab[:, :, 1]
    return int(np.sum(a > 155))


def qc_label(value: float, min_ok: float, max_ok: float,
             warn_low: float, warn_high: float, label: str) -> tuple:
    """Devuelve (texto, color) para un valor de estatus genérico."""
    if value < min_ok or value > max_ok:
        return f"{label}: {value:.0f}  [ERROR]", COLOR_ERROR
    if value < warn_low or value > warn_high:
        return f"{label}: {value:.0f}  [ALERTA]", COLOR_WARN
    return f"{label}: {value:.0f}  [OK]", COLOR_OK


def get_qc_status(brightness: float, sharpness: float) -> tuple:
    if brightness < QC_MIN_BRIGHTNESS or brightness > QC_MAX_BRIGHTNESS:
        return (f"Estatus: [ERROR] Brillo={brightness:.0f} (rango [{QC_MIN_BRIGHTNESS},{QC_MAX_BRIGHTNESS}])",
                COLOR_ERROR)
    if sharpness < QC_MIN_SHARPNESS:
        return (f"Estatus: [ERROR] Nitidez={sharpness:.0f} (min {QC_MIN_SHARPNESS:.0f})",
                COLOR_ERROR)
    if sharpness < QC_MIN_SHARPNESS * 1.5 or brightness < QC_MIN_BRIGHTNESS * 1.3:
        return f"Estatus: [ALERTA] B:{brightness:.0f} N:{sharpness:.0f}", COLOR_WARN
    return f"Estatus: [OK] Brillo:{brightness:.0f}  Nitidez:{sharpness:.0f}", COLOR_OK


# ── Calibración ───────────────────────────────────────────────────────────────

def calibrate_with_red_marker(frame: np.ndarray) -> float | None:
    blurred  = cv2.medianBlur(frame, MEDIAN_BLUR_KSIZE)
    lab      = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
    a_ch     = lab[:, :, 1]
    _, mask  = cv2.threshold(a_ch, 155, 255, cv2.THRESH_BINARY)
    kernel   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask     = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=2)
    mask     = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest  = max(contours, key=cv2.contourArea)
    px_area  = cv2.contourArea(largest)
    if px_area < 100:
        return None
    return MARKER_REAL_AREA_CM2 / px_area


# ── Segmentación ──────────────────────────────────────────────────────────────

def segment_tomato_leaf(frame: np.ndarray) -> np.ndarray | None:
    smooth  = cv2.medianBlur(frame, MEDIAN_BLUR_KSIZE)
    lab_img = pcv.rgb2gray_lab(rgb_img=smooth, channel="a")
    mask    = pcv.threshold.binary(gray_img=lab_img, threshold=GREEN_A_THRESHOLD,
                                   object_type="dark")
    mask    = pcv.fill(bin_img=mask, size=FILL_SIZE)
    mask    = pcv.fill_holes(bin_img=mask)
    return mask if mask.max() > 0 else None


# ══════════════════════════════════════════════════════════════════════════════
#  DIBUJO DE OVERLAYS
# ══════════════════════════════════════════════════════════════════════════════

def draw_safety_circle(canvas: np.ndarray) -> np.ndarray:
    h, w   = canvas.shape[:2]
    cx, cy = w // 2, h // 2
    radius = int(min(w, h) * 0.35)
    cv2.circle(canvas, (cx, cy), radius + 2, COLOR_BLACK, 2, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), radius, COLOR_CIRCLE, 2, cv2.LINE_AA)
    cs = 12
    cv2.line(canvas, (cx - cs, cy), (cx + cs, cy), COLOR_CIRCLE, 1, cv2.LINE_AA)
    cv2.line(canvas, (cx, cy - cs), (cx, cy + cs), COLOR_CIRCLE, 1, cv2.LINE_AA)
    label = "Zona optima (<5% error)"
    cv2.putText(canvas, label, (cx - radius, cy - radius - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_CIRCLE, 1, cv2.LINE_AA)
    return canvas


def draw_calibration_grid(canvas: np.ndarray, brightness: float,
                           sharpness: float, red_px: int) -> np.ndarray:
    """
    Dibuja un grid 3×3 con:
    - Cruz al centro del frame
    - Cruces en centros de los 4 cuadrantes de esquina
    - HUD con brillo, nitidez, píxeles rojos
    """
    h, w = canvas.shape[:2]
    # Tercios
    x1, x2 = w // 3, 2 * w // 3
    y1, y2 = h // 3, 2 * h // 3

    # Líneas del grid
    for x in (x1, x2):
        cv2.line(canvas, (x, 0), (x, h), COLOR_GRID, 1, cv2.LINE_AA)
    for y in (y1, y2):
        cv2.line(canvas, (0, y), (w, y), COLOR_GRID, 1, cv2.LINE_AA)

    # Función para dibujar una cruz
    def draw_cross(cx, cy, size=14, color=COLOR_CROSS, thickness=1):
        cv2.line(canvas, (cx - size, cy), (cx + size, cy), color, thickness, cv2.LINE_AA)
        cv2.line(canvas, (cx, cy - size), (cx, cy + size), color, thickness, cv2.LINE_AA)

    # Cruz central grande
    draw_cross(w // 2, h // 2, size=20, color=COLOR_CROSS, thickness=2)

    # Cruces en centros de los 4 cuadrantes de esquina (3×3)
    # Sup-izq, Sup-der, Inf-izq, Inf-der
    corners = [
        (x1 // 2,           y1 // 2),
        ((x2 + w) // 2,     y1 // 2),
        (x1 // 2,           (y2 + h) // 2),
        ((x2 + w) // 2,     (y2 + h) // 2),
    ]
    for cx, cy in corners:
        draw_cross(cx, cy, size=12, color=COLOR_CROSS)

    # ── HUD de calibración ──────────────────────────────────────────────────
    font     = cv2.FONT_HERSHEY_SIMPLEX
    panel_h  = 90
    overlay  = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, panel_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.75, canvas, 0.25, 0, canvas)

    # Título
    cv2.putText(canvas, "MODO CALIBRACION  [C] Ejecutar calibracion   [ESC] Volver al modo normal",
                (10, 20), font, 0.48, (100, 220, 255), 1, cv2.LINE_AA)

    # Brillo
    txt_b, col_b = qc_label(brightness, QC_MIN_BRIGHTNESS, QC_MAX_BRIGHTNESS,
                             QC_MIN_BRIGHTNESS * 1.3, QC_MAX_BRIGHTNESS, "Brillo L*")
    cv2.putText(canvas, txt_b, (10, 44), font, 0.5, col_b, 1, cv2.LINE_AA)

    # Nitidez
    txt_n, col_n = qc_label(sharpness, QC_MIN_SHARPNESS, 1e9,
                             QC_MIN_SHARPNESS * 1.5, 1e9, "Nitidez")
    cv2.putText(canvas, txt_n, (10, 64), font, 0.5, col_n, 1, cv2.LINE_AA)

    # Píxeles rojos
    px_color = COLOR_OK if red_px > 500 else COLOR_WARN
    cv2.putText(canvas, f"Px rojos: {red_px:,}", (10, 82), font, 0.5, px_color, 1, cv2.LINE_AA)

    return canvas


def apply_live_mask(frame: np.ndarray) -> np.ndarray:
    """Aplica overlay de máscara verde en tiempo real sobre el frame."""
    mask = segment_tomato_leaf(frame)
    view = frame.copy()
    if mask is not None:
        green_ov = np.zeros_like(frame)
        green_ov[mask > 0] = (0, 200, 80)
        cv2.addWeighted(view, 0.6, green_ov, 0.4, 0, view)
    return view


def draw_hud(canvas: np.ndarray, state: dict) -> np.ndarray:
    h, w   = canvas.shape[:2]
    font   = cv2.FONT_HERSHEY_SIMPLEX
    panel_h = 70
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, canvas, 0.25, 0, canvas)

    y = [22, 44, 62]
    qc_text, qc_color = state.get("qc_status", ("Sin datos QC", COLOR_WARN))
    cv2.putText(canvas, qc_text, (10, y[0]), font, 0.55, qc_color, 1, cv2.LINE_AA)

    if state.get("px_factor"):
        px_per_cm2 = 1.0 / state['px_factor']
        cv2.putText(canvas, f"CAL OK  {px_per_cm2:.2f} px/cm2",
                    (10, y[1]), font, 0.5, COLOR_OK, 1, cv2.LINE_AA)
    else:
        cv2.putText(canvas, "Sin calibrar — Presiona [C]",
                    (10, y[1]), font, 0.5, COLOR_WARN, 1, cv2.LINE_AA)

    if state.get("last_area_cm2") is not None:
        cv2.putText(canvas,
                    f"Ultima: {state['last_px']:.0f} px → {state['last_area_cm2']:.2f} cm2",
                    (10, y[2]), font, 0.48, COLOR_INFO, 1, cv2.LINE_AA)

    pid  = state.get("plant_id") or "Sin seleccionar"
    cnt  = state.get("capture_count", 0)
    mask_mode = "MASK ON" if state.get("show_mask") else ""
    cv2.putText(canvas, f"Planta: {pid}   Capturas: {cnt}  {mask_mode}",
                (w - 400, y[0]), font, 0.5, COLOR_WHITE, 1, cv2.LINE_AA)

    # Panel inferior — controles
    ctrl_y  = h - 20
    ov2     = canvas.copy()
    cv2.rectangle(ov2, (0, h - 30), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(ov2, 0.75, canvas, 0.25, 0, canvas)
    cv2.putText(canvas,
                "[P] Planta  [C] Calibrar  [SPACE] Capturar  [M] Mascara  [B] Ver ultima  [ESC] Salir",
                (10, ctrl_y), font, 0.42, (160, 160, 160), 1, cv2.LINE_AA)
    return canvas


# ══════════════════════════════════════════════════════════════════════════════
#  MENÚ DE SELECCIÓN DE PLANTA (OpenCV)
# ══════════════════════════════════════════════════════════════════════════════

def show_plant_menu(window_name: str, bg_frame: np.ndarray) -> str | None:
    """
    Muestra un overlay con la lista de plantas.
    Navegación: ↑↓ + Enter para confirmar. ESC para cancelar.
    Retorna el plant_id seleccionado o None si se cancela.
    """
    selected_idx = 0
    ITEMS        = PLANT_LIST
    custom_id    = ""
    typing_custom = False

    while True:
        canvas = bg_frame.copy()
        h, w   = canvas.shape[:2]

        # Overlay oscuro
        overlay = np.zeros_like(canvas)
        cv2.rectangle(overlay, (0, 0), (w, h), (10, 10, 10), -1)
        cv2.addWeighted(canvas, 0.35, overlay, 0.65, 0, canvas)

        # Caja del menú
        box_w, box_h = 400, min(len(ITEMS) * 32 + 80, h - 60)
        bx = (w - box_w) // 2
        by = (h - box_h) // 2
        cv2.rectangle(canvas, (bx, by), (bx + box_w, by + box_h), (30, 30, 30), -1)
        cv2.rectangle(canvas, (bx, by), (bx + box_w, by + box_h), (80, 80, 80), 1)

        # Título
        cv2.putText(canvas, "SELECCIONAR PLANTA", (bx + 60, by + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 220, 255), 1, cv2.LINE_AA)
        cv2.line(canvas, (bx, by + 36), (bx + box_w, by + 36), (60, 60, 60), 1)

        # Renderizar items visibles (scroll)
        visible_start = max(0, selected_idx - 7)
        visible_items = ITEMS[visible_start: visible_start + 15]

        for i, name in enumerate(visible_items):
            real_i = visible_start + i
            iy     = by + 50 + i * 28
            if real_i == selected_idx:
                cv2.rectangle(canvas, (bx + 4, iy - 18), (bx + box_w - 4, iy + 8),
                              (0, 100, 50), -1)
                color = COLOR_WHITE
            else:
                color = (180, 180, 180)
            cv2.putText(canvas, name, (bx + 14, iy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)

        # Si "Personalizado" seleccionado, mostrar campo de texto
        if ITEMS[selected_idx] == "Personalizado":
            ty = by + box_h - 42
            cv2.putText(canvas, f"ID: {custom_id}_", (bx + 14, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_INFO, 1, cv2.LINE_AA)
            cv2.putText(canvas, "Teclea el ID y presiona Enter", (bx + 14, ty + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 140, 140), 1, cv2.LINE_AA)
            typing_custom = True
        else:
            typing_custom = False

        cv2.imshow(window_name, canvas)
        # En Windows las flechas devuelven valores > 255.
        # Usar el byte de virtual-key (bits 16-23) para distinguir arriba/abajo.
        raw_key = cv2.waitKey(30)
        key     = raw_key & 0xFF
        vk      = (raw_key >> 16) & 0xFF   # VK_UP=38, VK_DOWN=40 en Windows

        # Códigos de flechas (también acepta W/S como alternativa)
        is_up   = vk == 38 or key in (ord('w'), ord('W'))
        is_down = vk == 40 or key in (ord('s'), ord('S'))

        if key == 27:   # ESC — cancelar
            return None
        elif key == 13:  # Enter — confirmar
            if ITEMS[selected_idx] == "Personalizado":
                return custom_id.strip() if custom_id.strip() else None
            return ITEMS[selected_idx]
        elif is_up:
            selected_idx = (selected_idx - 1) % len(ITEMS)
        elif is_down:
            selected_idx = (selected_idx + 1) % len(ITEMS)
        elif typing_custom:
            if key == 8 and custom_id:   # Backspace
                custom_id = custom_id[:-1]
            elif 32 <= key < 128 and key not in (ord('w'), ord('W'), ord('s'), ord('S')):
                custom_id += chr(key)


# ══════════════════════════════════════════════════════════════════════════════
#  GUARDADO DE CAPTURAS
# ══════════════════════════════════════════════════════════════════════════════

def save_capture(frame: np.ndarray, mask: np.ndarray,
                 plant_id: str, counter: int,
                 area_cm2: float, px_count: int,
                 timestamp: datetime, save_dir: Path) -> tuple[str, str]:
    """
    Guarda:
      - imagen compuesta: PlantID_N.jpg
      - imagen máscara:   PlantID_N_mask.jpg
    Retorna (path_composite, path_mask).
    """
    base      = f"{plant_id}_{counter}"
    path_comp = save_dir / f"{base}.jpg"
    path_mask = save_dir / f"{base}_mask.jpg"

    # Imagen compuesta (frame + overlay verde)
    composite  = frame.copy()
    green_ov   = np.zeros_like(frame)
    green_ov[mask > 0] = (0, 200, 80)
    composite  = cv2.addWeighted(composite, 0.65, green_ov, 0.35, 0)
    cv2.putText(composite, f"ID:{plant_id}  Area:{area_cm2:.2f}cm2  Px:{px_count}",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(composite, timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.imwrite(str(path_comp), composite, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # Imagen solo máscara (verde sobre negro)
    mask_img   = np.zeros_like(frame)
    mask_img[mask > 0] = (0, 200, 80)
    cv2.putText(mask_img, f"MASK — {plant_id}  {area_cm2:.2f}cm2",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path_mask), mask_img, [cv2.IMWRITE_JPEG_QUALITY, 95])

    return str(path_comp), str(path_mask)


# ══════════════════════════════════════════════════════════════════════════════
#  CSV
# ══════════════════════════════════════════════════════════════════════════════

def save_csvs(output_dir: Path, records: list[dict]):
    """Guarda Capturas_Datos.csv y Planta_Datos.csv."""
    if not records:
        return

    df = pd.DataFrame(records)

    # 1) Capturas_Datos.csv — una fila por captura
    capturas_path = output_dir / "Capturas_Datos.csv"
    df.to_csv(capturas_path, index=False, encoding="utf-8")

    # 2) Planta_Datos.csv — totales por planta
    resumen = (df.groupby("Plant_ID")
                 .agg(Total_Capturas=("Contador", "count"),
                      Total_Pixeles=("Pixeles_Hoja", "sum"),
                      Total_Area_cm2=("Area_Real_cm2", "sum"),
                      Area_Promedio_cm2=("Area_Real_cm2", "mean"))
                 .reset_index())
    resumen_path = output_dir / "Planta_Datos.csv"
    resumen.to_csv(resumen_path, index=False, encoding="utf-8")

    print(f"\n  CSVs guardados en: {output_dir.resolve()}")
    print(f"  · {capturas_path.name}")
    print(f"  · {resumen_path.name}")


# ══════════════════════════════════════════════════════════════════════════════
#  METADATA
# ══════════════════════════════════════════════════════════════════════════════

def write_metadata(output_dir: Path, session_info: dict):
    """Escribe metadata.txt en la carpeta de sesión."""
    path = output_dir / "metadata.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write("=" * 50 + "\n")
        f.write("  METADATOS DE SESIÓN — LAI Phenotyping Tool\n")
        f.write("=" * 50 + "\n\n")
        for k, v in session_info.items():
            f.write(f"  {k:<22}: {v}\n")
        f.write("\n" + "=" * 50 + "\n")
    print(f"  Metadata guardada en: {path.resolve()}")


# ══════════════════════════════════════════════════════════════════════════════
#  PROGRAMA PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  SISTEMA DE FENOTIPADO VEGETAL AVANZADO — LAI Phenotyping Tool")
    print("  OpenCV + PlantCV v4.x  |  Área Foliar Jitomate")
    print("=" * 70)
    print()

    # ── Datos de sesión ───────────────────────────────────────────────────
    inv_input    = input("  Invernadero / Ubicacion [Enter = CEERyB, UACh]: ").strip()
    invernadero  = inv_input if inv_input else "CEERyB, UACh"
    tipo_cultivo = input("  Tipo de cultivo (ej. Jitomate Saladette): ").strip() or "N/D"
    altura_raw   = input("  Altura de la camara sobre la planta (cm): ").strip()
    altura_cm    = altura_raw if altura_raw else "N/D"
    otros        = input("  Otros (notas adicionales, Enter para omitir): ").strip() or "—"

    # ── Carpeta de sesión (solo timestamp) ───────────────────────────────
    session_ts = datetime.now().strftime("%Y%m%d_%H%M")
    output_dir = Path(f"capturas/{session_ts}")
    output_dir.mkdir(parents=True, exist_ok=True)

    session_info = {
        "Fecha y hora":    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Invernadero":     invernadero,
        "Tipo de cultivo": tipo_cultivo,
        "Altura camara":   f"{altura_cm} cm",
        "Otros":           otros,
    }
    write_metadata(output_dir, session_info)

    print(f"\n  Carpeta de sesión: {output_dir.resolve()}")
    print("  Iniciando cámara...")
    print()

    # ── Cámara ────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("  ERROR: No se pudo abrir la cámara.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
    cap.set(cv2.CAP_PROP_AUTOFOCUS,      1)

    # ── Estado del sistema ────────────────────────────────────────────────
    state: dict = {
        "plant_id":         None,
        "px_factor":        None,
        "last_area_cm2":    None,
        "last_px":          0,
        "last_mask":        None,
        "last_saved_img":   None,   # np.ndarray de la última imagen compuesta
        "last_saved_data":  None,   # dict con datos de la última captura
        "capture_count":    0,
        "qc_status":        ("Calculando QC...", COLOR_WARN),
        "show_mask":        False,
        "mode":             "normal",   # "normal" | "calibracion"
    }

    # Contador por planta
    per_plant_counter: dict[str, int] = {}
    records: list[dict] = []

    WIN = "Fenotipado Foliar — LAI Tool"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1280, 750)

    print("  Sistema listo. Controles:")
    print("  [P] Seleccionar planta  [C] Calibrar  [SPACE] Capturar")
    print("  [M] Máscara  [B] Ver última  [ESC] Salir\n")

    # ── Bucle principal ───────────────────────────────────────────────────
    while True:
        ret, frame = cap.read()
        if not ret:
            cv2.waitKey(100)
            continue

        # Métricas QC en tiempo real
        gray       = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lab_rt     = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        brightness = compute_brightness(lab_rt)
        sharpness  = compute_sharpness(gray)
        state["qc_status"] = get_qc_status(brightness, sharpness)

        # ── Construir vista ────────────────────────────────────────────
        if state["mode"] == "calibracion":
            # Modo calibración: grid + métricas, sin máscara
            red_px = count_red_pixels(frame)
            view   = frame.copy()
            draw_calibration_grid(view, brightness, sharpness, red_px)

        elif state["show_mask"]:
            # Modo máscara en tiempo real
            view = apply_live_mask(frame)
            draw_safety_circle(view)
            draw_hud(view, state)

        else:
            # Modo normal
            view = frame.copy()
            draw_safety_circle(view)
            draw_hud(view, state)

        cv2.imshow(WIN, view)
        raw_key = cv2.waitKey(1)
        key     = raw_key & 0xFF

        # ── ESC ────────────────────────────────────────────────────────
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            print("\n  Saliendo del sistema...")
            break
        if key == 27:   # ESC
            if state["mode"] == "calibracion":
                # En modo calibración, ESC vuelve al modo normal
                state["mode"] = "normal"
                print("  Modo calibracion cerrado.")
                continue
            # En modo normal, ESC cierra el programa
            print("\n  Saliendo del sistema...")
            break

        # ── P — Seleccionar planta ─────────────────────────────────────
        elif key == ord('p') or key == ord('P'):
            pid = show_plant_menu(WIN, frame)
            if pid:
                state["plant_id"] = pid
                print(f"  Planta seleccionada: {pid}")

        # ── C — Modo calibración / ejecutar calibración ────────────────
        elif key == ord('c') or key == ord('C'):
            if state["mode"] == "normal":
                state["mode"] = "calibracion"
                print("  Entrando a modo calibración...")
            else:
                # Ejecutar calibración
                print("  Calibrando...")
                factor = calibrate_with_red_marker(frame)
                if factor is not None:
                    state["px_factor"] = factor
                    state["mode"]      = "normal"
                    px_per_cm2 = 1.0 / factor
                    print(f"  Calibrado: {factor:.6f} cm2/px  |  {px_per_cm2:.2f} px/cm2")
                    flash = frame.copy()
                    cv2.rectangle(flash, (0, 0), (flash.shape[1], flash.shape[0]),
                                  (0, 200, 80), 8)
                    cv2.putText(flash, f"CALIBRADO OK",
                                (30, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                                (0, 200, 80), 2, cv2.LINE_AA)
                    cv2.putText(flash, f"{factor:.6f} cm2/px   |   {px_per_cm2:.2f} px/cm2",
                                (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                                (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.imshow(WIN, flash)
                    cv2.waitKey(1500)
                else:
                    print("  Marcador rojo no detectado.")
                    flash = frame.copy()
                    cv2.rectangle(flash, (0, 0), (flash.shape[1], flash.shape[0]),
                                  (60, 60, 230), 8)
                    cv2.putText(flash, "MARCADOR NO DETECTADO",
                                (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                                (60, 60, 230), 2, cv2.LINE_AA)
                    cv2.imshow(WIN, flash)
                    cv2.waitKey(1000)

        # ── M — Toggle máscara ─────────────────────────────────────────
        elif key == ord('m') or key == ord('M'):
            if state["mode"] == "calibracion":
                state["mode"] = "normal"
            state["show_mask"] = not state["show_mask"]
            print(f"  Máscara: {'ON' if state['show_mask'] else 'OFF'}")

        # ── SPACE — Capturar ───────────────────────────────────────────
        elif key == ord(' '):
            if state["plant_id"] is None:
                print("  ✗ Primero selecciona una planta — Presiona [P]")
                continue
            if state["px_factor"] is None:
                print("  ✗ Primero calibra — Presiona [C]")
                continue

            print("  Segmentando hoja...")
            mask = segment_tomato_leaf(frame)

            if mask is None:
                print("  ✗ Hoja verde no detectada.")
                flash = frame.copy()
                cv2.rectangle(flash, (0, 0), (flash.shape[1], flash.shape[0]),
                              (60, 60, 230), 8)
                cv2.putText(flash, "HOJA NO DETECTADA",
                            (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                            (60, 60, 230), 2, cv2.LINE_AA)
                cv2.imshow(WIN, flash)
                cv2.waitKey(1200)
                continue

            pid       = state["plant_id"]
            px_count  = int(np.sum(mask > 0))
            area_cm2  = px_count * state["px_factor"]
            timestamp = datetime.now()

            # Contador por planta
            per_plant_counter[pid] = per_plant_counter.get(pid, 0) + 1
            plant_counter          = per_plant_counter[pid]
            state["capture_count"] += 1

            # Actualizar estado
            state["last_area_cm2"] = area_cm2
            state["last_px"]       = px_count
            state["last_mask"]     = mask

            # Guardar imágenes
            path_comp, path_mask_img = save_capture(
                frame, mask, pid, plant_counter, area_cm2, px_count, timestamp, output_dir)

            # Guardar imagen para tecla [B]
            composed = cv2.imread(path_comp)
            state["last_saved_img"]  = composed
            state["last_saved_data"] = {
                "plant_id":  pid,
                "counter":   plant_counter,
                "area_cm2":  area_cm2,
                "px_count":  px_count,
                "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            }

            # Registrar en memoria
            records.append({
                "Timestamp":      timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "Plant_ID":       pid,
                "Contador":       plant_counter,
                "Pixeles_Hoja":   px_count,
                "Area_Real_cm2":  round(area_cm2, 4),
                "Imagen":         Path(path_comp).name,
                "Imagen_Mascara": Path(path_mask_img).name,
            })

            print(f"  ✓ Captura {pid}_{plant_counter}:")
            print(f"    Píxeles: {px_count:,}   Área: {area_cm2:.2f} cm²")
            print(f"    Guardado: {path_comp}")

            # Feedback visual
            flash    = frame.copy()
            green_ov = np.zeros_like(frame)
            green_ov[mask > 0] = (0, 200, 80)
            flash = cv2.addWeighted(flash, 0.6, green_ov, 0.4, 0)
            cv2.rectangle(flash, (0, 0), (flash.shape[1], flash.shape[0]),
                          (0, 200, 80), 6)
            cv2.putText(flash, f"CAPTURA {pid}_{plant_counter} — {area_cm2:.2f} cm2",
                        (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (0, 200, 80), 2, cv2.LINE_AA)
            cv2.putText(flash, f"Pixeles: {px_count:,}",
                        (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(WIN, flash)
            cv2.waitKey(1500)

        # ── B — Ver última captura ─────────────────────────────────────
        elif key == ord('b') or key == ord('B'):
            if state["last_saved_img"] is None:
                print("  No hay capturas aún.")
            else:
                img  = state["last_saved_img"].copy()
                data = state["last_saved_data"]
                cv2.putText(img,
                            f"ID: {data['plant_id']}_{data['counter']}   "
                            f"Area: {data['area_cm2']:.2f} cm2   "
                            f"Px: {data['px_count']:,}",
                            (10, img.shape[0] - 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(img, data["timestamp"],
                            (10, img.shape[0] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
                cv2.imshow("Ultima captura — cualquier tecla para cerrar", img)
                cv2.waitKey(0)
                cv2.destroyWindow("Ultima captura — cualquier tecla para cerrar")

    # ── Limpieza y exportación final ──────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()

    save_csvs(output_dir, records)

    if records:
        df = pd.DataFrame(records)
        print(f"\n  {'─'*60}")
        print(f"  RESUMEN DE SESIÓN")
        print(f"  {'─'*60}")
        print(f"  Total capturas : {len(records)}")
        print(f"  Área promedio  : {df['Area_Real_cm2'].mean():.2f} cm²")
        print(f"  Área mínima    : {df['Area_Real_cm2'].min():.2f} cm²")
        print(f"  Área máxima    : {df['Area_Real_cm2'].max():.2f} cm²")
        print(f"  Desv. estándar : {df['Area_Real_cm2'].std():.2f} cm²")
        print(f"  Carpeta        : {output_dir.resolve()}")
        print(f"  {'─'*60}\n")
    else:
        print("\n  No se realizaron capturas en esta sesión.")

    print("  Sistema terminado correctamente.")


if __name__ == "__main__":
    main()
