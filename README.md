# Segmentación Semántica de Glándulas Intestinales en Histopatología de Colon (GlaS) mediante Arquitectura U-Net

**Autor:** Renato Andre Martinez Abanto  
**Curso:** Deep Learning & Bioimage Analysis (DLBA)  

---

## 1. Definición del Problema, Relevancia Biológica y Estadísticas del Dataset

La morfología de las glándulas intestinales es el criterio histopatológico principal para diagnosticar y gradificar el adenocarcinoma colorrectal. En tejido sano o adenoma bien diferenciado, las glándulas mantienen estructuras tubulares cerradas con un lumen central claro rodeado por células epiteliales; en tumores malignos mal diferenciados, esta arquitectura se fragmenta e invade el estroma circundante. Automatizar su delineación reduce la variabilidad inter-observador y agiliza la morfometría cuantitativa en patología digital.

### Características Técnicas y Estadísticas del Dataset (GlaS - MICCAI)
* **Modalidad de adquisición:** Microscopía de campo claro sobre cortes histológicos de colon con tinción Hematoxilina y Eosina (H&E).
* **Resolución espacial:** $\approx 0.62\,\mu\text{m/píxel}$ (magnificación óptica $20\times$).
* **Total de muestras válidas:** $165$ pares alineados imagen H&E / máscara experta anotada por patólogos.
* **Rango de dimensiones originales:** Alto entre $[430 - 522]\,\text{px}$ y ancho entre $[567 - 775]\,\text{px}$ (estandarizadas a $256 \times 256\,\text{px}$ para entrenamiento por lotes).
* **Balance de clases a nivel de píxel:** $\text{Glándulas} = 50.50\%$ vs. $\text{Fondo/Estroma} = 49.50\%$.
* **Partición reproducible (`seed = 42`):** $80\%$ Entrenamiento ($132$ imágenes), $10\%$ Validación ($16$ imágenes) y $10\%$ Prueba independiente ($17$ imágenes).

---

## 2. Ingeniería de Características y Exploración Visual (Pre-DL)

Antes de entrenar la red neuronal, se evaluó un flujo clásico de visión por computadora (`01_feature_engineering.png`):
1. **Deconvolución Espectral H&E (`separate_stains`):** Separación del canal de Hematoxilina para aislar los núcleos epiteliales (morado intenso) respecto al estroma eosinofílico.
2. **Suavizado Gaussiano ($\sigma = 2.0$) y Operador Sobel:** Resalte de gradientes en las membranas basales de las glándulas.
3. **Umbralización Global de Otsu:** Binarización automática por intensidad.

**Limitación del enfoque clásico:** Como se observa en el panel `01_feature_engineering.png`, el umbral de Otsu segmenta únicamente los anillos periféricos oscuros ricos en núcleos, dejando vacío el interior claro (lumen) de cada glándula y confundiendo núcleos estromales aislados con tejido glandular. Esto justifica la necesidad de una arquitectura Encoder-Decoder capaz de aprender contexto espacial completo.

---

## 3. Estructura Modular del Repositorio

```text
proyecto_final_dlba/
├── proyecto_final_dlba.ipynb             # Cuaderno reproducible con las 5 etapas ejecutadas
├── 01_feature_engineering.png            # Deconvolución H&E, Sobel y binarización Otsu
├── 02_curvas_entrenamiento.png           # Evolución de Train Loss vs. Val Loss
├── 03_evaluacion_test_paneles.png        # Comparativa H&E, GT, Predicción y Mapa de Error
├── best_unet_glas.pth                    # Pesos óptimos guardados en época 25
└── README.md                             # Documentación técnica y análisis de resultados
```

---

## 4. Arquitectura de Red Neuronal: `SimpleUNet`

Se implementó una arquitectura **U-Net** explícita en PyTorch ($467,809$ parámetros entrenables) diseñada para preservar tanto el contexto semántico global como la precisión geométrica de los bordes glandulares:
* **Encoder (Contracción):** Dos bloques `DoubleConv` (`Conv2d 3x3` + `BatchNorm2d` + `ReLU` $\times 2$) con filtros $[3 \rightarrow 32 \rightarrow 64]$ intercalados con `MaxPool2d(2)`.
* **Bottleneck:** Bloque `DoubleConv` ($64 \rightarrow 128$ canales) en resolución latente $64 \times 64$.
* **Decoder (Expansión) y Skip Connections:** Dos etapas de sobremuestreo mediante `ConvTranspose2d(stride=2)` concatenadas (`torch.cat`) con los mapas de características de alta resolución del encoder ($e_2$ y $e_1$) antes de cada `DoubleConv` $[128 \rightarrow 64 \rightarrow 32]$, finalizando con una convolución $1 \times 1$ hacia 1 canal de salida (logits).

---

## 5. Estrategia de Entrenamiento, Función de Pérdida y Regularización

* **Función de Pérdida Combinada (`BCE + Dice Loss`):** Integra `BCEWithLogitsLoss` (calibración probabilística píxel a píxel) con `Soft Dice Loss` (maximización directa del solapamiento estructural de toda la glándula, incluyendo el lumen interior).
* **Optimizador y Hiperparámetros:** `Adam` con tasa de aprendizaje $\text{lr} = 10^{-3}$, `batch_size = 8` durante $25$ épocas en GPU Tesla T4.
* **Data Augmentation Síncrono:** Rotaciones ortogonales aleatorias ($0^\circ, 90^\circ, 180^\circ, 270^\circ$) y volteos horizontales/verticales aplicados simultáneamente sobre imagen y máscara únicamente en el conjunto de entrenamiento (`train_loader`).

---

## 6. Dinámica de Entrenamiento y Checkpointing

La curva de aprendizaje (`02_curvas_entrenamiento.png`) muestra una convergencia estable sin sobreajuste:
* **Pérdida en Entrenamiento (`Train Loss`):** Descendió de $1.0184$ (Época 1) a $0.5268$ (Época 25).
* **Pérdida en Validación (`Val Loss`):** Descendió de $1.1158$ (Época 1) hasta alcanzar su mínimo global en la **Época 25 (`Val Loss = 0.5530`)**, punto donde se almacenó automáticamente el checkpoint `best_unet_glas.pth`.

---

## 7. Evaluación Cuantitativa en el Conjunto de Prueba (`Test`)

Evaluando el modelo óptimo (`best_unet_glas.pth`) sobre las **$17$ imágenes independientes de Test** (umbral de binarización $p > 0.5$):

| Métrica de Segmentación | Valor Promedio en Test ($n=17$) | Mejor Caso (Tejido Sano) | Peor Caso (Adenocarcinoma) |
| :--- | :---: | :---: | :---: |
| **Dice Coefficient (F1-espacial)** | **$0.8457$ ($84.57\%$)** | $0.948$ | $0.642$ |
| **IoU (Índice de Jaccard)** | **$0.7429$ ($74.29\%$)** | $0.901$ | $0.472$ |
| **Exactitud por Píxel (Accuracy)** | **$0.8460$ ($84.60\%$)** | — | — |

---

## 8. Análisis Crítico de Fallos, Limitaciones y Trabajo Futuro

El panel cualitativo (`03_evaluacion_test_paneles.png`) permite diagnosticar el comportamiento clínico del modelo:
1. **Casos de Éxito (`Dice = 0.948`):** En mucosa colónica bien organizada, `SimpleUNet` segmenta con precisión tanto el epitelio periférico como el lumen central blanco de cada glándula, superando por completo la limitación del umbral de Otsu.
2. **Casos de Fallo (`Dice = 0.642`):** En muestras de adenocarcinoma mal diferenciado (fila inferior de `03_evaluacion_test_paneles.png`), las glándulas pierden su lumen circular y se fusionan con un estroma densamente infiltrado. Esto genera **Falsos Positivos (rojo)** en regiones estromales con alta densidad nuclear y fusión de bordes entre glándulas adyacentes.
3. **Limitaciones y Mejoras Futuras:**
   * **Pérdida de bordes en glándulas cercanas:** Incorporar *Boundary Loss* o mapas de pesos morfológicos en las fronteras inter-glandulares evitaría que glándulas vecinas se fusionen en una sola máscara.
   * **Variabilidad de tinción H&E:** Aplicar normalización de color (Macenko o Reinhard) antes de ingresar a la red reduciría la sensibilidad frente a láminas con sobre-tinción de Eosina.
   * **Resolución:** Aumentar la entrada de $256 \times 256$ a $384 \times 384$ o $512 \times 512$ permitiría capturar detalles nucleares más finos en tumores de alto grado.
