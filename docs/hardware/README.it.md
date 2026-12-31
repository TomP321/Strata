# Hardware utilizzato

[English](README.md) · [Strata](../lang/README.it.md) · [Installazione](../INSTALL.md) · [Ottimizzazioni](../optimizations/README.it.md) · [Mappa degli esperti](../lang/ESPERTI.it.md)

Abbiamo eseguito **DeepSeek-V4.1-Flash-1214 Abliterated** in una sola sessione sulla macchina descritta qui.
I [nove file del modello](../INSTALL.md#put-the-files-together) occupano **310,99 GiB** sul disco NVMe.
Il modello usa insieme le due schede, la RAM di sistema e il disco.

| Componente | Macchina di sviluppo |
| --- | --- |
| CPU | AMD Ryzen Threadripper 1920X · 12 core, 24 thread · AVX2 |
| Memoria | 128 GiB DDR4 · 2 nodi NUMA |
| Schede video | 2 × NVIDIA GeForce RTX 4060 Ti · 16 GiB ciascuna · PCIe 3.0 ×8 per scheda |
| Disco | SSD NVMe da 512 GB |
| Sistema | Ubuntu 24.04.3 LTS · x86-64 |
| CUDA | Driver NVIDIA 580.105.08 · CUDA Toolkit 13.0.88 · `sm_89` |

Abbiamo mantenuto le frequenze di fabbrica e il limite predefinito di 165 W per scheda.
Il limite indica il massimo consentito. Durante una richiesta puoi leggere il consumo effettivo con `nvidia-smi`.

## Come si dividono il lavoro le schede

| All’avvio | CUDA 0 | CUDA 1 |
| --- | ---: | ---: |
| Layer principali | 0–19 | 20–39 |
| Esperti condivisi di Mix-256G | 20 | 20 |
| Esperti instradati di Mix-256G fissi in VRAM | 170 | 228 |
| Tutti gli esperti instradati residenti, compresi quelli fissi | 717 | 748 |
| VRAM occupata dopo il caricamento | 15.594 MiB | 15.586 MiB |

CUDA 0 esegue anche la parte visiva BF16 e DSpark. I tre blocchi di DSpark hanno i numeri 40–42 nel
motore. A loro appartengono 24 dei 717 esperti residenti sulla prima scheda. CUDA 1 esegue la proiezione
finale Q6_K.

Il [rapporto di avvio](../../engine/src/dsv41/ds4_model.cu) ha contato **1.465** esperti instradati
residenti sulle GPU e **14.279** assegnati alla CPU tra modello principale e DSpark. Il motore ha copiato
tutti i 14.279 in RAM (104,9 GB), sui due nodi NUMA. Gli esperti condivisi si contano a parte. Il totale
dei residenti esclude i posti di riserva e le copie temporanee. Può cambiare con la memoria libera all’avvio.

I due file Engram MXFP8 originali occupano 189,13 GiB su disco. Strata legge le righe e i relativi fattori
di scala quando servono ai layer 1 e 14. Lascia spazio per la compilazione, i file temporanei e i log.

## Controlla la tua macchina

```sh
lscpu -e=CPU,CORE,SOCKET,NODE
nvidia-smi topo -m
nvidia-smi --query-gpu=index,name,memory.used,memory.total,power.limit --format=csv
df -h .
```

Prima dell’avvio puoi controllare le dimensioni dei file e le impostazioni con `terminal/strata check`.
Dopo il caricamento cerca in `terminal/.state/server.log` la divisione dei layer e la riga che termina
con `40 shared, 398 routed`.

## Avvio a freddo su uno Xeon

Abbiamo [misurato l’avvio completo](../optimizations/README.it.md#come-carichiamo-gli-esperti-allavvio)
anche su **un solo Xeon E5-2680 v4** con 4 × 32 GiB di DDR4-2133, un nodo NUMA e due RTX 4060 Ti
da 16 GiB ciascuna. I nove file erano su un SSD NVMe PNY CS1030 da 500 GB (PCIe 3.0 ×4, ext4).
Abbiamo usato Ubuntu 26.04.1 LTS, driver 580.196.11 e CUDA Toolkit 13.0.88.
La [guida allo Xeon](../XEON_E5_2680_V4.md) descrive i canali di memoria, i collegamenti PCIe e i thread della CPU.
