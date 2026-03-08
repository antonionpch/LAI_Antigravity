# LAI Phenotyping Tool 🌿
## Sistema de Fenotipado Vegetal Avanzado — Tesis ME

Script profesional de visión computacional para la **medición automatizada de Área Foliar (LAI)** en hojas de jitomate, con calibración automática de escala, control de calidad en tiempo real y registro científico de datos.

---

## 🚀 Instalación

### 1. Crear y activar entorno virtual (recomendado)
```bash
python -m venv venv_phenotyping

# Windows
venv_phenotyping\Scripts\activate

# Linux / macOS
source venv_phenotyping/bin/activate
```

### 2. Instalar dependencias
```bash
pip install -r requirements.txt
```

> **Nota:** PlantCV puede tardar varios minutos en instalarse. Requiere Python ≥ 3.10.

---

## ▶️ Ejecución

```bash
python plant_phenotyping.py
```

El script solicitará el **ID de la Planta** al inicio (ej. `TOM-001`).

---

## 🎮 Controles de Teclado

| Tecla | Acción |
|-------|--------|
| `C` | Calibrar — detectar marcador rojo (3×3 cm) |
| `ESPACIO` | Capturar frame y medir área foliar |
| `M` | Alternar vista normal / máscara binaria |
| `Q` | Salir y exportar CSV final |

---

## 📐 Protocolo de Uso

1. **Preparar la escena:** Colocar la hoja de jitomate sobre fondo negro o blanco neutro.
2. **Marcador de calibración:** Situar el cuadrado rojo de **3×3 cm** (9 cm²) en el mismo plano focal que la hoja.
3. **Verificar QC:** El HUD indicará el estado de brillo y nitidez. Asegúrate que muestre **QC OK** (verde).
4. **Centrar en Círculo de Seguridad:** Mantener la hoja dentro del círculo cian para minimizar distorsión óptica (<5% error).
5. **Calibrar `[C]`:** El sistema calculará automáticamente el factor píxel → cm².
6. **Capturar `[SPACE]`:** Segmenta la hoja y registra el área.
7. **Salir `[Q]`:** Exporta resumen estadístico y CSV completo.

---

## 📁 Estructura de Salida

```
capturas/
└── TOM-001_20260307/
    ├── TOM-001_20260307_143022_12p45cm2.jpg   ← imagen anotada
    ├── TOM-001_20260307_143055_13p10cm2.jpg
    ├── TOM-001_20260307_datalog.csv            ← registro incremental
    └── TOM-001_20260307_resumen_final.csv      ← resumen con estadísticas
```

### Formato del CSV

| Timestamp | Plant_ID | Pixeles_Hoja | Area_Real_cm2 |
|---|---|---|---|
| 2026-03-07 14:30:22 | TOM-001 | 145230 | 12.4512 |
| 2026-03-07 14:30:55 | TOM-001 | 152870 | 13.1063 |

---

## 🔬 Metodología Técnica

### Calibración (Fase 1)
- Detección del marcador rojo mediante umbral en el **canal 'a' de LAB** (valores > 155)
- El canal 'a' es robusto frente a variaciones de iluminación (desacoplado del brillo)
- Factor de conversión: `cm²/px = 9.0 cm² / área_marcador_px`

### Segmentación Foliar (Fase 2)
1. **Filtro de mediana** (`cv2.medianBlur`, k=5) → elimina vellosidades del jitomate
2. **Canal 'a' de LAB** → el verde tiene valores bajos (~100–115), el rojo altos
3. **`pcv.threshold.binary`** en modo `dark` → binariza hoja verde
4. **`pcv.fill`** → elimina artefactos menores (< 150 px²)
5. **`pcv.fill_holes`** → rellena huecos internos de la hoja

### Control de Calidad (QC)
| Métrica | Método | Umbral |
|---|---|---|
| Brillo | Canal L* de LAB, media | 40 ≤ L* ≤ 220 |
| Nitidez | Varianza del Laplaciano | ≥ 80 |

### Círculo de Seguridad
Radio = 35% del lado menor del frame → cubre la zona de **distorsión radial < 5%** típica en lentes estándar.

---

## 🛠️ Requisitos de Hardware

- Cámara USB o integrada (resolución mínima recomendada: 1280×720)
- Marcador de referencia: **cuadrado rojo brillante de 3×3 cm** (papel o plástico rígido)
- Fondo neutro (negro o blanco) para mejor segmentación

---

## 📚 Referencias

- **PlantCV v4.x:** [plantcv.danforthcenter.org](https://plantcv.danforthcenter.org/)
- **OpenCV:** [docs.opencv.org](https://docs.opencv.org/)
- Fahlgren, N. et al. (2015). *Lights, camera, action: High-throughput plant phenotyping is ready for a close-up.* Current Plant Biology.
