# Declaración de uso de IA — Lab 6 (Fine-tuning de BERT)

## Herramienta
Claude Code (Anthropic), usado como asistente conversacional dentro del entorno de desarrollo.

## Para qué se usó

**1. Parte A — Embeddings con Sentence-BERT (celdas A.1, A.2, A.3).**
Se le pidió implementar las funciones `emb_corpus`, `buscar` (similitud coseno) y `ndcg_medio`, y conectarlas con los qrels del Lab 3 para medir el nDCG sin afinar. Luego se pidió el pipeline de fine-tuning con `InputExample`, `DataLoader` y `MultipleNegativesRankingLoss`.
*Qué dio:* el código completo de las tres celdas.
*Qué se hizo con eso:* se revisó que la función `buscar` usara similitud coseno correctamente (producto punto dividido entre normas), que los pares de entrenamiento solo tomaran relevancias ≥ 2 (positivos reales), y que `ndcg_medio` calculara DCG/IDCG igual que en el Lab 3. Se verificó que el código corriera sin errores antes de aceptarlo.

**2. Parte B — Clasificación de sentimiento (celdas B.1 a B.5).**
Se le pidió cargar `cardiffnlp/tweet_sentiment_multilingual` (config `spanish`), obtener los mapeos `id2lab`/`lab2id`, submuestrear train a 2000 ejemplos, tokenizar con BETO, configurar `TrainingArguments` con lr=2e-5 y `fp16` condicional según disponibilidad de GPU, calcular `compute_metrics` con accuracy y F1-macro, y generar la matriz de confusión y reporte por clase.
*Qué dio:* el código de cada celda.
*Qué se hizo con eso:* se revisó que `fp16=USE_GPU` garantizara compatibilidad tanto en CPU local como en GPU (T4 de Colab), que `compute_metrics` calculara F1-macro (no micro) para el desbalance de clases, y que el pipeline de inferencia (celda B.5) usara `truncation=True` para no romper con textos largos del corpus. Los comentarios sobre domain shift (tuits vs. noticias) se redactaron después de entender la diferencia de dominio, no copiando texto generado automáticamente.

**3. Parte C — NER con CoNLL-2002 (celdas C.1 a C.5).**
Se le pidió cargar `conll2002` config `es`, implementar `tokeniza_y_alinea` con alineación BIO (primera subpalabra toma la etiqueta, resto -100), configurar `AutoModelForTokenClassification` con `DataCollatorForTokenClassification`, y evaluar con `seqeval`.
*Qué dio:* el código completo de las cinco celdas.
*Qué se hizo con eso:* se revisó con detalle la función `tokeniza_y_alinea` porque es el corazón del lab: se verificó que `word_ids()` devuelve `None` para `[CLS]`/`[SEP]` (que deben marcarse -100), que la condición `wid != prev_word` distingue correctamente la primera subpalabra de las siguientes, y que el `remove_columns` elimina las columnas originales incompatibles con PyTorch. La reconstrucción de secuencias en C.4 (filtrar -100 antes de pasar a seqeval) también se verificó contra la documentación de seqeval.

**4. Setup del entorno (.venv y .gitignore).**
Se le pidió crear el entorno virtual con los paquetes necesarios y actualizar el .gitignore para excluir checkpoints y caché de HuggingFace.
*Qué dio:* los comandos de instalación y las entradas del .gitignore.
*Qué se hizo con eso:* se verificó que todos los paquetes importaran correctamente (`transformers`, `sentence-transformers`, `datasets`, `seqeval`, `accelerate`, `torch`, `scikit-learn`) antes de cerrar el setup.

## Qué no se delegó a la IA

- El **entendimiento de por qué la alineación de subpalabras es necesaria** (BERT tokeniza en subpalabras y las etiquetas NER son por palabra, no por subpalabra) se trabajó antes de revisar el código generado; se comprendió que sin este paso el modelo intentaría aprender etiquetas inconsistentes.
- La **justificación de F1-macro sobre accuracy** para sentimiento se derivó del desbalance real de clases del dataset (más negativos/positivos que neutrales en tuits), no se aceptó una explicación genérica.
- La **discusión de domain shift** (tuits vs. noticias periodísticas en el corpus chiapaneco) se redactó a partir del contraste observado entre el lenguaje informal de entrenamiento y el tono periodístico objetivo del corpus, no como texto automático.
- La **advertencia metodológica de la Parte A** (que con solo ~8 pares de entrenamiento la mejora en nDCG puede ser pequeña o ruidosa) se entendió y se dejó explícita: el valor evaluable es el pipeline correcto, no el número resultante.
- Todas las celdas se revisaron y validaron antes de aceptarlas; ningún código fue aceptado sin comprender qué hace cada línea.

La IA se usó para producir borradores de **código** (tokenización, entrenamiento, evaluación). El entendimiento de cada componente, la justificación de las decisiones (lr, épocas, métrica de evaluación, estrategia de alineación) y el análisis de resultados son del autor.
