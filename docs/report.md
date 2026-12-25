# cuAdaptGEMM — Moltiplicazione Adattiva di Matrici in CUDA

**Corso:** Sistemi di Elaborazione Accelerata — Università di Bologna  
**Autore:** Daniele Maccagnan  

---

## 1. Introduzione

Il prodotto tra matrici è un'operazione base in molti ambiti, dal deep learning al calcolo scientifico, ma non esiste un unico kernel GPU che vada sempre bene per ogni caso. Le prestazioni cambiano molto in base alle dimensioni delle matrici, alla presenza di batch, alla sparsità e a come sono distribuiti i valori non-zero nelle righe.

L'obiettivo di **cuAdaptGEMM** è realizzare una piccola libreria *header-only* in CUDA C++ per il prodotto tra matrici in precisione `FP32`, coprendo sia il caso **Densa × Densa** (2D e 3D per batch di matrici) sia il caso **Sparsa × Densa** in formato **CSR**. Al posto di usare un solo algoritmo fisso, il progetto integra un **dispatcher** che sceglie automaticamente il kernel più adatto in base alle caratteristiche delle matrici in ingresso.

Ogni kernel scritto da zero viene verificato rispetto a un'implementazione sequenziale su CPU e confrontato con le librerie NVIDIA di riferimento (**cuBLAS** e **cuSPARSE**), misurando anche gli overhead di analisi, conversione e trasferimento dati per capire in quali casi la scelta dinamica conviene davvero.

---

## 2. Struttura del Progetto

Il progetto è strutturato in file header inclusi direttamente da `main.cu`, in modo da poterlo compilare su Colab con un solo comando:

```bash
nvcc -O3 -arch=native main.cu -lcublas -lcusparse -o cuAdaptGEMM
```

I file principali sono:

* **`utilities/Matrix.h`**: definisce `Matrix<T>`. Invece di usare un vettore 2D, la matrice è salvata in un unico `std::vector<T>` lineare (*row-major*), perché CUDA richiede memoria contigua (l'elemento `(row, col)` si trova in `row * cols + col`). Contiene anche il prodotto su CPU, ottimizzato dividendo la matrice in blocchi `64x64` (`BLOCK_SIZE = 64`) per tenere i dati in cache L1/L2 e avere un confronto CPU più realistico.
* **`utilities/Sparse_Matrix.h`**: definisce `SparseMatrixCSR<T>`, che converte una matrice densa in formato **CSR** (`row_ptr`, `col_idx`, `values`). Ho scelto CSR invece di COO perché comprime gli indici di riga in `row_ptr` ed è molto più efficiente in memoria e durante il calcolo. Include anche il prodotto Sparsa × Densa su CPU (`multiply_Dense`), il calcolo della sparsità (`getSparsity`) e il calcolo dello sbilanciamento delle righe (`getSkewRatio`).
* **`utilities/mat_creator.hpp`**: contiene i generatori di matrici in memoria host: matrici dense casuali (`matrix_Gen_Float`), matrici sparse uniformi (`sparse_Matrix_Gen_Float`) e matrici sparse sbilanciate (`skewed_Sparse_Matrix_Gen_Float`), utili per simulare casi reali con poche righe molto dense e tante righe quasi vuote.
* **`utilities/M_Utility.hpp`**: raccoglie le macro per il controllo errori (`CHECK`, `CHECK_CUBLAS`, `CHECK_CUSPARSE`), il timer CPU (`cpuSecond`, `correct_Time`) e la funzione `checkResult` per confrontare i risultati GPU con quelli CPU usando una tolleranza relativa.
* **`kernels/dense_kernels.cuh`**: contiene i kernel CUDA per il prodotto Densa × Densa (`Naive` e `Shared Memory`, entrambi in versione 2D e 3D).
* **`kernels/sparse_kernels.cuh`**: contiene i kernel CUDA 2D per il prodotto Sparsa × Densa (`Row-Splitting` e `Merge-Based`).
* **`kernels/dispatcher.cuh`**: gestisce il lancio dei kernel custom (`kernel_Launcher`), di `cuBLAS` e `cuSPARSE`, e implementa la logica del `dispatcher`.
* **`kernels/tests.cuh`**: implementa le funzioni di benchmark (`handle_Run`, `run_Test`, `run_Sparse_Test`).
* **`main.cu`**: punto di ingresso; inizializza la GPU e gli handle, genera le matrici di test e lancia l'intera suite di benchmark.

---

## 3. Funzionamento degli Algoritmi

In tutti i kernel ho usato `const` e `__restrict__` sui puntatori di input per aiutare il compilatore a sfruttare la cache in sola lettura.

### 3.1 Densa × Densa (`kernels/dense_kernels.cuh`)

Per ogni algoritmo denso ho scritto **due kernel separati**: uno **2D** per singole matrici e uno **3D** per gestire batch di matrici tramite `blockIdx.z`. Anche se la versione 3D potrebbe gestire il caso 2D, tenere una versione dedicata al 2D evita calcoli di offset inutili quando `batch_dim == 1`.

* **Naive (`mul_MatrixNaive_2D` / `3D`)**: è la versione base usata come punto di partenza. Ogni thread calcola un elemento `MatC[iy * k + ix]` leggendo direttamente dalla Global Memory tutta la riga di `A` e tutta la colonna di `B`. È semplice, ma fa moltissimi accessi ridondanti alla memoria globale.
* **Shared Memory (`mul_MatrixShared_2D<TILE_SIZE>` / `3D`)**: applica lo stesso principio del *tiling* usato su CPU, ma sfruttando la Shared Memory della GPU. Ho usato un parametro template `TILE_SIZE` (`16` o `32`) per poter scegliere la dimensione del tile a tempo di compilazione.
  * Ad ogni passo, i thread del blocco caricano un blocco `TILE_SIZE × TILE_SIZE` di `A` e uno di `B` in `shared_A` e `shared_B` (mettendo `0.0f` se fuori dai bordi della matrice), si sincronizzano con `__syncthreads()` e accumulano il prodotto parziale con `#pragma unroll`.
  * Per evitare **bank conflict** negli accessi alla Shared Memory, ho aggiunto un padding `+1` sulla seconda dimensione:
    ```cpp
    __shared__ float shared_A[TILE_SIZE][TILE_SIZE + 1];
    __shared__ float shared_B[TILE_SIZE][TILE_SIZE + 1];
    ```

### 3.2 Sparsa × Densa (`kernels/sparse_kernels.cuh`)

Per il prodotto Sparsa × Densa ($A_{\text{CSR}} \times B_{\text{dense}} = C_{\text{dense}}$) ho implementato solo la versione 2D e ho scelto due algoritmi diversi dalla letteratura, perché nessuno dei due è sempre il migliore:

* **Row-Splitting (`mul_SparseMatrix_RowSplitting_2D`)**:
  * Assegna **1 warp (32 thread) a ogni riga di `A`**, mentre i 32 thread del warp lavorano su 32 colonne consecutive di `B` e `C` (garantendo accessi coalescenti).
  * Invece della Shared Memory, usa il *register tiling*: i thread del warp caricano 32 elementi non-zero della riga di `A` nei propri registri privati e se li scambiano direttamente tramite `__shfl_sync(0xffffffff, ...)`, evitando di passare da memoria globale o condivisa.
  * È molto veloce quando le righe hanno più o meno lo stesso numero di non-zero, perché non usa operazioni atomiche e richiede un solo lancio di kernel. Se però la matrice è molto sbilanciata, alcuni warp finiscono subito mentre altri restano bloccati sulle righe lunghe.

* **Merge-Based (`mul_SparseMatrix_MergePartition_2D` + `mul_SparseMatrix_MergeCompute_2D`)**:
  * Nasce proprio per risolvere lo sbilanciamento del carico: invece di dividere il lavoro per righe, assegna a ogni blocco esattamente lo stesso numero di non-zero (`NZ_PER_BLOCK`, parametrizzato via template a `128` o `256`).
  * È diviso in due kernel separati per non ripetere calcoli:
    1. `MergePartition_2D`: esegue una ricerca binaria su `row_ptr` per trovare da quale riga deve partire ciascun blocco (`tile_start_row`).
    2. `MergeCompute_2D`: ogni warp scorre il proprio intervallo di non-zero a gruppi di 32 usando `__shfl_sync`. Quando supera la fine di una riga (`curr_row_end`), scrive il risultato accumulato in `MatC`: fa una **scrittura diretta** se l'intera riga è dentro quel blocco, oppure usa `atomicAdd` se la riga è divisa a cavallo tra due blocchi, evitando race condition.

---

## 4. Spiegazione del Dispatcher

Il dispatcher si trova in `kernels/dispatcher.cuh` ed è separato dai launcher veri e propri (`kernel_Launcher`), che si occupano di calcolare `grid` e `block` e lanciare il kernel richiesto.

### Caso Denso
Il dispatcher calcola il numero totale di operazioni del prodotto:
$$\text{total\_ops} = \text{batch\_dim} \cdot r \cdot h \cdot k$$
e lo confronta con la soglia `LARGE_THRESHOLD = 256 * 256 * 256`:
* Se `total_ops < LARGE_THRESHOLD`: lancia **`SHARED` con `TILE_SIZE = 16`**, così da creare più blocchi e tenere occupati più SM anche su matrici piccole/medie.
* Se `total_ops >= LARGE_THRESHOLD`: lancia **`SHARED` con `TILE_SIZE = 32`**, che riduce maggiormente gli accessi alla memoria globale quando c'è già abbastanza parallelismo per saturare la GPU.

### Caso Sparso
Per scegliere tra `Row-Splitting` e `Merge-Based`, il dispatcher guarda lo sbilanciamento delle righe calcolato da `getSkewRatio()` in `Sparse_Matrix.h`:
$$\text{skew\_ratio} = \frac{\max(\text{nnz per riga})}{\text{media}(\text{nnz per riga})}$$
* Se `skew_ratio <= 3.0f`: la matrice è bilanciata, quindi lancia **`ROW_SPLITTING`**.
* Se `skew_ratio > 3.0f`: la matrice ha poche righe molto piene e tante quasi vuote, quindi lancia **`MERGE_BASED`** (con `nz_per_block = 256`) per distribuire il lavoro in modo uniforme.

---

## 5. Funzionamento dei Test e Risultati

### 5.1 Come funzionano i benchmark (`kernels/tests.cuh` e `main.cu`)

Per confrontare i kernel in modo corretto e senza falsare i tempi, ho impostato i test così:

* **Stessa precisione FP32 per cuBLAS:** in `main.cu` imposto `cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH)`, in modo da disabilitare l'uso automatico di TF32 sui Tensor Core di A100/L4 e confrontare FP32 puro contro FP32 puro.
* **Warmup e verifica separati dal timing (`handle_Run`):** prima di misurare il tempo, viene fatto un singolo lancio preceduto da `cudaMemset(d_MatC, 0, bytesC)` e controllato con `checkResult`. Farlo fuori dal ciclo di misura è necessario sia per riscaldare la GPU sia per non far fallire `checkResult` sul kernel `Merge-Based` (che usando `atomicAdd` sommerebbe i risultati di più iterazioni).
* **Misura su GPU e metriche:** il tempo puro su GPU è misurato con `cudaEvent_t` facendo la media su **30 iterazioni**. Oltre ai millisecondi, vengono stampati:
  * i **GFLOP/s** (calcolati con $2 \cdot \text{batch} \cdot r \cdot h \cdot k$ nel denso e $2 \cdot \text{nnz} \cdot k$ nello sparso, cioè i GFLOP/s effettivi sul solo lavoro utile dei non-zero);
  * la **percentuale rispetto alla baseline** (`cuBLAS` per il denso, `cuSPARSE` per lo sparso).
* **Misura separata degli overhead (`run_Sparse_Test`):** prima di cronometrare i kernel sparsi, il programma misura e stampa separatamente quanto costano l'**analisi** (`getSparsity` + `getSkewRatio`), la **conversione `Dense -> CSR`** su CPU e la **copia H2D** degli array CSR su GPU.

### 5.2 Suite di test in `main.cu`
* **Densi 2D e 3D:** `32×32`, `128×128`, `1024×1024`, rettangolare `300×450 × 450×200`, stress test `1024×4096 × 4096×1024`, e test 3D batched (`128×128` con `batch=8`, `256×256` con `batch=64`).
* **Sparsi uniformi (sweep):** `1024×1024` con sparsità al `50%, 70%, 80%, 90%, 95%, 98%, 99%` per trovare il punto in cui il kernel sparso supera `Shared 32`, più `512×1024` (`97%`) e `2048×2048` (`98%`).
* **Sparsi sbilanciati (skewed):** `1024×1024` e `2048×2048` con il 2% di righe al 60% di densità e il restante 98% allo 0.2%, per testare `Merge-Based` e il `Dispatcher`.

### 5.3 Risultati sperimentali

*(Sezione da completare con le tabelle e i grafici ottenuti su NVIDIA A100 e NVIDIA L4)*

* **Risultati Densa × Densa (A100 / L4):** *[inserire risultati]*
* **Sweep di sparsità uniforme e crossover:** *[inserire risultati]*
* **Test su matrici sbilanciate (Row-Splitting vs Merge-Based):** *[inserire risultati]*
* **Analisi degli overhead (Analisi + Conversione CSR + H2D vs Calcolo):** *[inserire risultati]*

---

## 6. Sviluppi Futuri

* **Fallback automatico al denso nel dispatcher sparso:** aggiungere al dispatcher la soglia di sparsità ricavata sperimentalmente dallo sweep, così che sotto una certa sparsità venga scelto direttamente `Shared 32` evitando il costo della conversione CSR.
* **Prodotto Sparsa × Sparsa (SpGEMM):** completare la libreria implementando il prodotto `CSR × CSR -> CSR` (ad esempio con l'algoritmo di Gustavson in due fasi, simbolica e numerica, usando hash table in Shared Memory) e confrontarlo con `cusparseSpGEMM`.
* **Ottimizzazioni avanzate per il denso:** per avvicinarsi di più alle prestazioni di `cuBLAS`, si potrebbero introdurre *2D register tiling* (più elementi di output calcolati da ogni thread), accessi vettoriali `float4`, *double buffering* o l'uso dei Tensor Core tramite API **WMMA** (FP16 con accumulo in FP32).
* **CUDA Streams e memoria pinned:** usare `cudaMallocHost` e stream asincroni per sovrapporre i trasferimenti `H2D`/`D2H` al calcolo, soprattutto nei test batched.
* **Test su matrici reali:** reintrodurre un parser per file `.mtx` così da testare il dispatcher su matrici reali prese dalla *SuiteSparse Matrix Collection*.