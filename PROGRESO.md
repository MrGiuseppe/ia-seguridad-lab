# Estado de Progreso — Ingeniería de IA y Seguridad Adversarial

- **Última actualización:** 2026-12-07
- **Posición actual:** Módulo 1 — Subtema 1.1 (Escalares, vectores, matrices y tensores)
- **Estado del Mini-Modelo:** No iniciado (Próximo: Matriz de bigramas 4x4)
- **Notas técnicas:** Entorno local en Python + PyTorch puro. Verificación manual obligatoria antes de código.

---

## 1. Álgebra Lineal, Cálculo y Estadística Aplicada
- [ ] Escalares, vectores, matrices y tensores (`Scalars`, `Vectors`, `Matrices`, `Tensors`)
- [ ] Rango, forma y difusión de tensores (`Tensor Rank`, `Shape`, `Broadcasting`)
- [ ] Producto punto, producto externo y producto de Hadamard (`Dot Product`, `Outer Product`, `Hadamard Product`)
- [ ] Multiplicación general de matrices (`GEMM - General Matrix Multiply`)
- [ ] Normas vectoriales ($L_1$, $L_2$, $L_\infty$ `Norms`)
- [ ] Métricas de distancia y similitud: Similitud del coseno (`Cosine Similarity`), Distancia euclidiana (`Euclidean Distance`), Distancia de Manhattan (`L1 Distance`)
- [ ] Valores propios y vectores propios (`Eigenvalues & Eigenvectors`)
- [ ] Descomposición en valores singulares (`SVD - Singular Value Decomposition`)
- [ ] Análisis de componentes principales (`PCA - Principal Component Analysis`)
- [ ] Derivadas parciales, vector gradiente, matriz jacobiana y matriz hessiana (`Partial Derivatives`, `Gradient`, `Jacobian`, `Hessian`)
- [ ] Regla de la cadena en cálculo multivariable (`Multivariable Chain Rule`)
- [ ] Distribuciones de probabilidad: Gaussiana/Normal, Bernoulli, Categórica, Multinomial (`Probability Distributions`)
- [ ] Funciones de probabilidad: `Softmax`, `Log-Softmax`, `Sigmoid`
- [ ] Teoría de la información: Entropía (`Entropy`), Entropía cruzada (`Cross-Entropy`), Divergencia KL (`Kullback-Leibler Divergence`), Perplejidad (`Perplexity`), Información mutua (`Mutual Information`)

## 2. Hardware, Cómputo Paralelo y Formatos Numéricos
- [ ] Arquitecturas de cómputo: `CPU` vs. `GPU` vs. `TPU` vs. `NPU`
- [ ] Núcleos especializados: `CUDA Cores`, `Tensor Cores`
- [ ] Memoria de video y ancho de banda (`VRAM`, `HBM - High Bandwidth Memory`, `Memory Bandwidth`)
- [ ] Intensidad aritmética y cuellos de botella (`Arithmetic Intensity`, `Compute-Bound` vs. `Memory-Bound`)
- [ ] Representación en punto flotante: `FP64`, `FP32`, `TF32`, `FP16`, `BF16` (`Bfloat16`), `FP8` (`E4M3`, `E5M2`)
- [ ] Formatos enteros y de cuantización: `INT8`, `INT4`, `NF4` (`NormalFloat4`), `GGUF`, `GPTQ`, `AWQ`, `EXL2`, `HQQ`
- [ ] Estrategias de entrenamiento distribuido (`DDP`, `Tensor Parallelism`, `Pipeline Parallelism`, `Expert Parallelism`, `ZeRO 1/2/3`, `FSDP`)
- [ ] Optimización a nivel de GPU: `Kernel Fusion`, `FlashAttention` (v1, v2, v3), `PagedAttention` (`vLLM`)

## 3. Fundamentos de Deep Learning y Redes Neuronales
- [ ] Perceptrón y Perceptrón Multicapa (`Perceptron`, `MLP`)
- [ ] Teorema de aproximación universal (`Universal Approximation Theorem`)
- [ ] Pesos, sesgos, parámetros e hiperparámetros (`Weights`, `Biases`, `Parameters`, `Hyperparameters`)
- [ ] Funciones de activación (`Sigmoid`, `Tanh`, `ReLU`, `Leaky ReLU`, `GELU`, `SiLU / Swish`, `SwiGLU`, `GeGLU`)
- [ ] Propagación hacia adelante (`Forward Pass`)
- [ ] Funciones de pérdida (`MSE`, `Cross-Entropy Loss`, `Contrastive Loss`, `Triplet Loss`, `InfoNCE`)
- [ ] Retropropagación, grafos computacionales y diferenciación automática (`Backpropagation`, `Computational Graphs`, `Autograd`)
- [ ] Optimizadores (`SGD`, `Momentum`, `RMSprop`, `Adam`, `AdamW`, `Lion`, `Muon`)
- [ ] Planificadores de tasa de aprendizaje (`Linear Warmup`, `Cosine Annealing / Decay`)
- [ ] Problemas de gradientes y soluciones (`Vanishing/Exploding Gradients`, `Gradient Clipping`, `Xavier/Glorot`, `Kaiming/He`)
- [ ] Regularización y normalización (`Dropout`, `Weight Decay`, `BatchNorm`, `LayerNorm`, `RMSNorm`, `Pre-Norm` vs. `Post-Norm`)

## 4. Procesamiento de Texto, Tokenización y Embeddings
- [ ] Algoritmos de tokenización de subpalabras (`BPE`, `BBPE`, `WordPiece`, `Unigram`, `SentencePiece`)
- [ ] Métricas y fenómenos de tokenización (`Vocab Size`, `Token IDs`, `Token Fertility`, `Glitch Tokens`)
- [ ] Tokens especiales y de control (`<bos>`, `<eos>`, `<pad>`, `<unk>`, `<sep>`, `<cls>`, formato `ChatML`)
- [ ] Embeddings estáticos clásicos (`Word2Vec`, `GloVe`, `FastText`)
- [ ] Embeddings contextuales, `Embedding Matrix`, `Unembedding Matrix` y `Weight Tying`
- [ ] Modelos de embedding modernos (`Bi-Encoders`, `Cross-Encoders`, `ColBERT / MaxSim`, `Matryoshka / MRL`)
- [ ] Geometría de los embeddings (`Latent Space`, `Semantic Space`, `Curse of Dimensionality`, `Anisotropy`)
- [ ] Codificación posicional (`Sinusoidal`, `Learned`, `ALiBi`, `RoPE`, `YaRN`, `NTK-Aware Scaling`)

## 5. Arquitectura Transformer y Variantes Modernas
- [ ] Paper fundacional: *"Attention Is All You Need"* (`Encoder-Decoder`)
- [ ] Familias arquitectónicas (`Encoder-Only`, `Decoder-Only`, `Encoder-Decoder`)
- [ ] Mecanismo de atención (`Self-Attention`, `Scaled Dot-Product Attention`, matrices `Q`, `K`, `V`)
- [ ] Atención causal (`Causal / Masked Self-Attention`) y atención cruzada (`Cross-Attention`)
- [ ] Variantes de eficiencia en atención (`MHA`, `MQA`, `GQA`, `MLA`, `SWA`, `Sparse Attention`, `Ring Attention`)
- [ ] Bloque `FFN`, Flujo residual (`Residual Stream`) y conexiones residuales (`Skip Connections`)
- [ ] Mezcla de expertos (`MoE`: `Router`, `Top-K Routing`, `Load Balancing Loss`, `Shared/Fine-Grained Experts`)
- [ ] Arquitecturas Post-Transformer / Sub-cuadráticas (`SSMs`, `Mamba`, `Mamba-2`, `RWKV`, `Linear Attention`, `Jamba`)

## 6. Ciclo de Entrenamiento de un LLM
- [ ] Curación y limpieza de datasets (`MinHash`, `SimHash`, `Perplexity Filtering`, `PII Scrubbing`, `Synthetic Data`, `Data Mixing`)
- [ ] Leyes de escalado (`Kaplan`, `Chinchilla`, `Compute-Optimal` vs. `Inference-Optimal`)
- [ ] Objetivos de pre-entrenamiento (`CLM`, `MLM`, `FIM`)
- [ ] Pre-entrenamiento continuo y adaptación de dominio (`CPT`)
- [ ] Post-entrenamiento - `SFT` (`Instruction Tuning`, `Chat Templates`, multi-turno)
- [ ] Post-entrenamiento - Alineación (`RLHF`, `Reward Models`, `PPO`, `DPO`, `ORPO`, `KTO`, `GRPO`, `Constitutional AI`, `RLAIF`)
- [ ] Ajuste fino eficiente en parámetros (`PEFT`: `LoRA`, `QLoRA`, `DoRA`, `Adapters`, `Prefix Tuning`, `Prompt Tuning`)
- [ ] Fusión de modelos (`SLERP`, `TIES-Merging`, `DARE`, `Task Arithmetic`, `Model Soups`)
- [ ] Destilación de conocimiento (`Knowledge Distillation` / `Logit Distillation`)

## 7. Inferencia, Decodificación y Optimización en Producción
- [ ] Generación autorregresiva (`Autoregressive Generation`)
- [ ] Fases de inferencia (`Prefill Phase` vs. `Decode Phase`)
- [ ] Gestión de memoria en inferencia (`KV Cache`, cuantización de `KV Cache`, `Prompt/Prefix Caching`)
- [ ] Salidas crudas (`Logits`, `Logprobs`, `Temperature Scaling`)
- [ ] Estrategias de muestreo (`Greedy`, `Beam Search`, `Top-K`, `Top-P`, `Min-P`, `Typical Sampling`, penalizaciones)
- [ ] Decodificación restringida y estructurada (`GBNF`, `JSON Schema Enforcement`, `FSM` - `Outlines`/`XGrammar`, `Logit Bias`)
- [ ] Aceleración de inferencia (`Speculative Decoding`, `Medusa`, `Eagle`)
- [ ] Mecánica de ventana de contexto (*"Lost in the Middle"*, *"Needle-in-a-Haystack"* `NIAH`)

## 8. RAG, Recuperación de Información y Bases de Datos Vectoriales
- [ ] Estrategias de fragmentación (`Fixed-size`, `Recursive`, `Semantic`, `Markdown`, `Parent-Child`, `Chunk Overlap`)
- [ ] Motores de bases de datos vectoriales (`Qdrant`, `Milvus`, `Weaviate`, `Pinecone`, `Chroma`, `pgvector`, `FAISS`)
- [ ] Algoritmos de búsqueda aproximada (`ANN`: `HNSW`, `IVF`, `PQ`, `SQ`, `DiskANN`, `LSH`)
- [ ] Recuperación dispersa y búsqueda léxica (`TF-IDF`, `BM25`, `SPLADE`)
- [ ] Búsqueda híbrida y fusión de resultados (`RRF - Reciprocal Rank Fusion`, `Linear Combination`)
- [ ] Patrones avanzados de RAG (`Query Expansion`, `Multi-Query`, `HyDE`, `Reranking`, `Contextual Retrieval`, `GraphRAG`, `Agentic RAG`, `CRAG`)

## 9. Agentes, Razonamiento y Multimodalidad
- [ ] Patrones de prompting y razonamiento (`Zero/Few-Shot`, `CoT`, `ToT`, `GoT`, `Self-Consistency`, `ReAct`, `Reflexion`)
- [ ] Cómputo en tiempo de prueba y modelos de razonamiento (`PRM` vs. `ORM`, `MCTS`, `RLVR`)
- [ ] Uso de herramientas (`Tool Use / Function Calling`, `Tool Schemas`, llamadas paralelas, `Code Execution Sandboxes`)
- [ ] Protocolos y arquitecturas de agentes (`MCP`, `A2A`, memoria a corto y largo plazo)
- [ ] Multimodalidad (`ViT`, `CLIP`, `SigLIP`, proyectores `MLP`/`Q-Former`, `EnCodec`, `Whisper`, `Latent Diffusion`, `U-Net`, `DiT`)

## 10. Interpretabilidad Mecanicista (Cómo "piensa" por dentro)
- [ ] Hipótesis de superposición (`Superposition Hypothesis`)
- [ ] Polisemanticidad vs. Monosemanticidad (`Polysemanticity` vs. `Monosemanticity`)
- [ ] Autoencoders dispersos (`SAEs`) y aprendizaje de diccionarios (`Dictionary Learning`)
- [ ] Análisis de circuitos (`Circuit Analysis`) y cabezas de inducción (`Induction Heads`)
- [ ] Inspección interna (`Logit Lens`, `Tuned Lens`)
- [ ] Intervención causal (`Activation Patching` / `Causal Tracing`)
- [ ] Vectores de dirección (`Steering Vectors` / `Activation Engineering`)

## 11. Evaluación y Benchmarks
- [ ] Métricas intrínsecas y clásicas (`Perplexity`, `BLEU`, `ROUGE`, `BERTScore`)
- [ ] Evaluación automatizada (`LLM-as-a-Judge`, `Pairwise Comparison`, `Elo`)
- [ ] Benchmarks generales, de código y razonamiento (`MMLU`, `MMLU-Pro`, `GSM8K`, `MATH`, `HumanEval`, `SWE-bench`, `GPQA`, `ARC-AGI`, `HellaSwag`)
- [ ] Benchmarks y herramientas de seguridad/robustez (`HarmBench`, `JailbreakBench`, `AdvBench`, `CyberSecEval`, `Garak`, `PyRIT`)

## 12. Seguridad en IA, Ataques Adversariales y Defensas
- [ ] Estándares y marcos de referencia (`OWASP Top 10 for LLMs`, `MITRE ATLAS`, `NIST AI RMF`)
- [ ] Inyección de prompts (`Direct`, `Indirect / XPIA`, `Context Overflow`, `Payload Splitting`, `Virtualization / Roleplay`)
- [ ] Evasión de alineación / Jailbreaking (`GCG`, `AutoDAN`, `PAIR`, `TAP`, `Crescendo`, ofuscación, `Many-Shot Jailbreaking`)
- [ ] Ataques a los pesos y extracción (`Abliteration`, `Backdoor / Trojan Triggers`, `Model Extraction`, `Weight Exfiltration`)
- [ ] Ataques a datos y sistemas RAG (`Data Poisoning`, `RAG Poisoning`, `Embedding Inversion`, `MIA`, `Training Data Extraction`)
- [ ] Vulnerabilidades en agentes y sistemas conectados (`Excessive Agency`, `Confused Deputy`, `MCP Tool Poisoning / Rug Pulls`, exfiltración por Markdown/URL, `Insecure Output Handling`)
- [ ] Arquitecturas defensivas y mitigaciones (`Llama Guard`, `ShieldGemma`, `NeMo Guardrails`, `Perplexity Filters`, `Canary Tokens`, `Privilege Separation / Dual LLM / CaMeL`, `Differential Privacy`, `Machine Unlearning`, `Watermarking / SynthID`)
