# Guía de Uso — Apple Vision Field App

## ¿Qué hace esta app?

Analiza fotos de manzanas y entrega dos resultados principales:
1. **Diámetro estimado** de la manzana en cm y mm (calibrado con mediciones reales)
2. **Porcentaje de color** — cuánto de la manzana es roja, amarilla o verde

---

## Cómo correr la app

### Paso 1 — Abrir la terminal en la carpeta del proyecto

```
cd c:\Users\salva\Depth-Anything-V2
```

### Paso 2 — Activar el entorno virtual

```
depth_env_win\Scripts\activate
```

Sabes que está activo cuando ves `(depth_env_win)` al inicio de la línea.

### Paso 3 — Lanzar la app

```
streamlit run app.py
```

El navegador se abre automáticamente en **http://localhost:8501**

Si no se abre solo, escríbelo tú en el navegador.

### Para cerrar la app

Presiona `Ctrl + C` en la terminal.

---

## Cómo usar la app paso a paso

### 1. Sube una imagen
- Haz clic en **"Browse files"** o arrastra una foto de manzana
- Formatos aceptados: JPG, JPEG, PNG

### 2. Elige la región de análisis
Tienes 3 opciones:

| Opción | Cuándo usarla |
|--------|--------------|
| **Full image (no mask)** | La manzana ocupa casi toda la foto |
| **Center crop %** | La manzana está centrada — pon 60–80% |
| **Bounding box (pixels)** | Quieres definir exactamente qué área analizar |

> Recomendado: **Center crop %** con 70–75% para la mayoría de fotos de campo.

### 3. Espera el análisis
- Primera imagen: ~30 segundos (carga el modelo)
- Imágenes siguientes: ~15 segundos (modelo ya está en memoria)

### 4. Lee los resultados

**Sección de tamaño (Depth Estimation):**
- 🍎 **Diameter (calibrated)** — diámetro estimado en cm y mm
- 📏 **Distance to apple** — distancia aproximada de la cámara a la manzana
- ✅ **Calibration accuracy** — precisión: ±0.22 cm de error promedio

**Sección de color (Color Analysis):**
- 🔴 **Red %** — porcentaje rojo
- 🟡 **Yellow %** — porcentaje amarillo
- 🟢 **Green %** — porcentaje verde
- ⬜ **Other %** — píxeles no clasificados (sombras, reflejos)

### 5. Ajustes opcionales (Sidebar izquierdo)
- **Blur size** — suaviza la imagen antes del análisis de color (reduce ruido)
- **Erode kernel** — recorta los bordes de la máscara (útil si hay fondo en el borde)
- **Trim bottom %** — elimina la parte de abajo de la máscara (quita el tallo/soporte)
- **Min saturation / Min value** — filtra píxeles muy oscuros o muy apagados
- **Depth mask erosion** — cuánto erosionar la máscara para el análisis de profundidad

### 6. Descargar resultados
Al final de la página hay dos botones:
- **Download color overlay** — imagen con los colores resaltados
- **Download depth map** — mapa de profundidad en colores

---

## Archivos del proyecto

### Archivos principales

| Archivo | Qué hace |
|---------|---------|
| `app.py` | La aplicación web completa (Streamlit) |
| `apple_color_pipeline.py` | Lógica de análisis de color HSV |

### Modelos de IA (no modificar)

| Archivo | Qué hace |
|---------|---------|
| `metric_depth/checkpoints/depth_anything_v2_metric_hypersim_vitl.pth` | Modelo de profundidad métrica (300M parámetros) |

### Calibraciones (resultado de tus experimentos)

| Archivo | Qué contiene |
|---------|-------------|
| `metric_depth/calibration/depth_calibration.json` | Calibración de distancia: scale=0.2730, offset=0.0916 |
| `metric_depth/calibration/diameter_calibration.json` | Calibración de diámetro: scale=0.2639, offset=7.28 cm, MAE=0.22 cm |

### Datos de entrenamiento/validación

| Archivo | Qué contiene |
|---------|-------------|
| `apple_depth_validation.xlsx` | Mediciones reales: 12 manzanas con diámetro (mm) y distancia (cm) |
| `metric_depth/apple_point_measurements.csv` | Coordenadas D/N de 8 manzanas con diámetro real anotado |
| `metric_depth/outputs_robust/validation_results.csv` | Resultados de validación de distancia (12 manzanas) |
| `metric_depth/experiment_diameter_output/mask_method_results.csv` | Resultados del experimento de diámetro (8 manzanas) |

### Imágenes de ejemplo con máscaras

| Archivos | Qué son |
|---------|---------|
| `assets/examples/A01.jpg` … `A12.jpg` | Fotos de las 12 manzanas del experimento |
| `assets/examples/A01_mask.png` … | Máscaras binarias de 8 manzanas (A01–A04, A07, A09, A10, A12) |

### Scripts de análisis (para correr desde terminal, no desde la app)

| Script | Qué hace |
|--------|---------|
| `metric_depth/analyze_existing_apple_masks.py` | Estima diámetro con puntos D/N manuales |
| `metric_depth/apple_size_pipeline.py` | Pipeline completo: máscara → profundidad → tamaño |
| `metric_depth/fit_depth_calibration.py` | Ajusta calibración lineal de distancia |
| `metric_depth/run_full_validation.py` | Corre validación en batch de múltiples imágenes |
| `metric_depth/run_metric.py` | Carga y corre el modelo de profundidad |

---

## Cómo funciona el cálculo de diámetro

```
1. El modelo analiza la imagen y crea un mapa de profundidad (metros por píxel)
2. Se aplica la máscara para quedarse solo con píxeles de la manzana
3. Se calcula: raw_diff = percentil_95 − percentil_5 de esos valores de profundidad
4. Se aplica la calibración: diámetro = 0.2639 × raw_diff + 7.28 cm
5. Resultado: diámetro en cm con ±0.22 cm de error promedio
```

La calibración fue ajustada con **8 manzanas reales** medidas con regla, con diámetros entre 73–83 mm, a distancias de 10–50 cm.

---

## Problemas comunes

| Problema | Solución |
|---------|---------|
| `localhost refused to connect` | Correr `streamlit run app.py` en la terminal |
| App muy lenta | Normal en CPU — el modelo tarda ~20 seg por imagen |
| Diámetro muy diferente al real | Asegúrate de que la máscara cubra solo la manzana, no el fondo |
| Colores incorrectos | Ajusta los rangos HSV en el sidebar → expander "HSV Color Ranges" |
| `ModuleNotFoundError` | Activa el entorno: `depth_env_win\Scripts\activate` |

---

## Resumen rápido (para abrir la app en cualquier momento)

```bash
cd c:\Users\salva\Depth-Anything-V2
depth_env_win\Scripts\activate
streamlit run app.py
```

Abrir en el navegador: **http://localhost:8501**
