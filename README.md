# Examen de Tercera Unidad — Inteligencia Artificial (SIS070)

**Universidad Andina del Cusco — EPIS** · Semestre 2026-II
**Alumno:** Delgado Ramírez, Omar Fabricio — **Código:** 022100269G
**Docente:** Ing. Lazo Mamani, Juan Carlos

Variantes Transformer (BERT, GPT-2, ViT), inferencia en CPU y diagnóstico de fine-tuning. Sin entrenamiento: todo corre en CPU en pocos segundos.

## Contenido

| Archivo | Descripción |
|---|---|
| `Examen_Unidad3_Transformers_CPU_SIS070.ipynb` | Cuaderno resuelto y ejecutado (celdas 1–3 del examen + celdas de resolución de las preguntas 1, 3, 4, 5, 7 y 8). Incluye las salidas. |
| `Examen_Unidad3_Resuelto_Delgado.docx` | Examen en Word con carátula, respuestas justificadas y evidencia de ejecución. |
| `capturas/` | Imágenes de cada celda ejecutada (código y salida). |

## Cómo ejecutarlo en local (VS Code)

1. Instalar Python 3.10+ y la extensión **Jupyter** de VS Code.
2. Instalar dependencias:
   ```
   pip install torch transformers huggingface_hub pandas jupyter
   ```
3. Abrir el `.ipynb`, elegir el kernel de Python y pulsar **Run All**. La primera vez descarga configuraciones y el modelo `prajjwal1/bert-tiny` (muy ligero).

## Notas

- El código termina en una letra (G), por lo que la celda 1 usa el **último dígito numérico (9)** para asignar la frase: *"El ajuste fino adapta un modelo preentrenado a una tarea específica."*
- La celda 3 incluye un respaldo (`BertTokenizer`/`BertModel`) por si `AutoTokenizer` falla en versiones recientes de `transformers`, ya que `bert-tiny` no declara `model_type`.

## Resultados principales

- ViT-Base: (224/16)² = **196 parches**.
- d_k = 768 / 12 = **64**.
- Celda 3: **27 tokens**, `len(hidden_states)` = **3**, shape de `hidden_states[0]` = **(1, 27, 128)**.
- Exp. A: learning rate demasiado alto. Exp. B: sobreajuste y costo cuadrático de la atención.
