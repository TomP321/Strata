# Quali esperti sono cambiati?

[English](../EXPERTS.md) · [Installazione](../INSTALL.md) · [Modello](ORCAROUTER.it.md) · [Hardware](../hardware/README.it.md) · [Ottimizzazioni](../optimizations/README.it.md)

Ogni esperto ha un layer e un ID. **L7/337** è l’esperto 337 del layer 7. Le sue tre matrici erano
tutte IQ1_S. Ora usano **IQ2_S, IQ2_S e IQ3_XXS**. Lo stesso ID in un altro layer indica pesi diversi.

![Ogni riga è un layer. In verde gli esperti instradati di Mix-256G, in arancione il condiviso.](../media/expert-map.svg)

Leggi ogni riga da sinistra a destra. **L** indica il layer. **S** è l’esperto condiviso, attivo per
ogni token. Seguono gli ID da 0 a 383. Il numero a destra conta i segni verdi. Il router F32 continua
a scegliere sei ID per token. DSpark ha tre blocchi propri, esclusi dalla mappa.

**Cerca un ID.** Scarica [experts.html](../experts.html) e aprilo nel browser. Funziona anche senza
connessione. Scegli un layer e inserisci un ID. Seleziona **Solo ID modificati** per vedere le caselle
verdi. Con **Condiviso** vedi le matrici attive per ogni token. L’indirizzo termina con il layer e
l’ID, per esempio `#L7/337`. Puoi anche leggere la tabella qui sotto direttamente su GitHub.

## Campioni di sviluppo AI e sicurezza

I **rombi blu** indicano gli 11 ID scelti usando domande sullo sviluppo di modelli AI e codice Python.
I **cerchi viola** indicano i 10 scelti usando domande sul riconoscimento delle minacce e sulla difesa.
Questi 21 ID sono compresi nei 341 segni verdi. Il campione indica dove abbiamo visto spesso un ID.
Lo stesso esperto può intervenire anche in altri compiti.

<!-- groups -->
- **AI · 11** L9/150, L14/256, L26/63, L27/363, L28/352, L30/2, L32/221, L33/198, L33/306, L34/65, L35/215.
- **SEC · 10** L6/309, L16/26, L17/146, L21/304, L22/288, L24/140, L25/362, L33/207, L33/228, L34/287.
<!-- /groups -->

## Formati per layer

I tre formati seguono l’ordine **gate / up / down**. La dicitura × 3 indica lo stesso formato per le
tre matrici. Solo gli ID elencati usano i formati della colonna Mix-256G. Tutti gli altri mantengono
quelli della colonna Mix-128G.

| Esperto condiviso | gate | up | down |
| --- | --- | --- | --- |
| Mix-128G | Q5_K | Q5_K | Q5_K |
| In uso nei 40 layer | Q6_K | Q8_0 | Q6_K |

<!-- layers -->
| GPU | Layer | Mix-128G | Mix-256G | ID |
| ---: | ---: | --- | --- | --- |
| 0 | 0 | IQ1_S × 3 | IQ2_S / IQ2_S / IQ3_XXS | 91, 110, 321, 324 |
| 0 | 1 | IQ1_S × 3 | IQ2_S / IQ2_S / IQ3_XXS | 136, 150, 213, 217 |
| 0 | 2 | IQ1_S × 3 | IQ2_S / IQ2_S / IQ3_XXS | 37, 93, 139, 154, 228, 268, 375 |
| 0 | 3 | IQ1_S × 3 | IQ2_S / IQ2_S / IQ3_XXS | 26, 148, 167, 224, 226, 330, 349 |
| 0 | 4 | IQ1_S × 3 | IQ3_XXS / IQ3_XXS / IQ2_S | 23, 66, 195, 221, 278 |
| 0 | 5 | IQ1_S × 3 | IQ3_XXS × 3 | 25, 37, 40, 93, 136, 187, 304, 305, 315, 369 |
| 0 | 6 | IQ1_S × 3 | IQ2_S / IQ2_S / IQ3_XXS | 5, 51, 72, 79, 120, 125, 159, 162, 251, 255, 257, 309, 333 |
| 0 | 7 | IQ1_S × 3 | IQ2_S / IQ2_S / IQ3_XXS | 7, 19, 44, 123, 157, 164, 211, 250, 263, 337 |
| 0 | 8 | IQ1_M / IQ1_M / IQ1_S | IQ3_XXS / IQ3_XXS / IQ2_S | 14, 29, 67, 164, 178, 186, 222, 229, 248, 320, 350 |
| 0 | 9 | IQ1_S × 3 | IQ3_XXS × 3 | 66, 77, 107, 134, 150, 168, 197, 258, 263, 266, 285, 302, 308 |
| 0 | 10 | IQ1_S × 3 | IQ3_XXS × 3 | 127, 146, 162, 165, 251, 253, 284, 292, 296, 324, 339 |
| 0 | 11 | IQ1_S × 3 | IQ3_XXS × 3 | 50, 73, 98, 99, 178, 196, 233, 294, 333 |
| 0 | 12 | IQ1_S × 3 | IQ3_XXS × 3 | 73, 139, 151, 214, 261, 376 |
| 0 | 13 | IQ1_S × 3 | IQ3_XXS / IQ3_XXS / IQ3_S | 89, 139, 157, 258, 282 |
| 0 | 14 | IQ1_S × 3 | IQ3_XXS × 3 | 18, 185, 235, 256, 291, 368, 375 |
| 0 | 15 | IQ1_S × 3 | IQ3_XXS / IQ3_XXS / MXFP4 | 4, 34, 61, 66, 192, 272, 326, 347 |
| 0 | 16 | IQ1_S × 3 | IQ3_XXS × 3 | 20, 26, 46, 97, 111, 212, 245, 263, 300, 304, 370 |
| 0 | 17 | IQ1_S × 3 | IQ3_XXS / IQ3_XXS / IQ3_S | 36, 55, 67, 146, 161, 197, 212, 220, 275, 329, 360, 370 |
| 0 | 18 | IQ1_S × 3 | IQ3_XXS × 3 | 34, 91, 97, 117, 147, 267, 375 |
| 0 | 19 | IQ1_S / IQ1_S / IQ1_M | IQ3_XXS × 3 | 10, 128, 194, 264, 285 |
| 1 | 20 | IQ1_S × 3 | IQ3_XXS / IQ3_XXS / MXFP4 | 42, 51, 94, 143, 196, 279, 280, 282, 307 |
| 1 | 21 | IQ1_M / IQ1_M / IQ1_S | IQ3_XXS / IQ3_XXS / IQ3_S | 4, 15, 62, 89, 151, 177, 208, 211, 251, 304, 327, 366, 367 |
| 1 | 22 | IQ1_S × 3 | IQ3_XXS / IQ3_XXS / IQ3_S | 52, 121, 131, 158, 277, 288, 342, 373, 377 |
| 1 | 23 | IQ1_S × 3 | IQ3_S / IQ3_S / MXFP4 | 60, 81, 97, 152, 171, 205, 358, 373 |
| 1 | 24 | IQ1_S × 3 | MXFP4 × 3 | 10, 12, 47, 57, 138, 139, 140, 176, 326, 332, 383 |
| 1 | 25 | IQ1_S / IQ1_S / IQ2_XXS | MXFP4 × 3 | 7, 45, 67, 231, 260, 321, 323, 347, 359, 362 |
| 1 | 26 | IQ1_S / IQ1_S / IQ1_M | MXFP4 × 3 | 63, 116, 134, 136, 262, 265, 276, 341 |
| 1 | 27 | IQ1_S × 3 | MXFP4 × 3 | 69, 77, 89, 105, 264, 363 |
| 1 | 28 | IQ1_M / IQ1_M / IQ2_XXS | MXFP4 × 3 | 11, 38, 44, 101, 175, 181, 213, 332, 348, 352, 367 |
| 1 | 29 | IQ1_S × 3 | MXFP4 × 3 | 9, 55, 72, 75, 103, 187, 225, 289 |
| 1 | 30 | IQ1_S / IQ1_S / IQ1_M | MXFP4 × 3 | 2, 99, 110, 137, 161, 171, 263, 356, 379 |
| 1 | 31 | IQ1_M / IQ1_M / IQ1_S | IQ3_XXS / IQ3_XXS / MXFP4 | 19, 40, 52, 88, 141, 229, 276, 287, 312, 360, 372, 376 |
| 1 | 32 | IQ1_S × 3 | MXFP4 × 3 | 56, 122, 193, 201, 221, 248, 283 |
| 1 | 33 | IQ1_S / IQ1_S / IQ2_XXS | IQ3_XXS / IQ3_XXS / MXFP4 | 13, 16, 134, 161, 169, 198, 207, 228, 274, 306, 339, 359 |
| 1 | 34 | IQ1_S × 3 | MXFP4 / MXFP4 / IQ3_S | 65, 69, 73, 120, 162, 178, 235, 287 |
| 1 | 35 | IQ1_S × 3 | IQ3_XXS × 3 | 59, 61, 70, 89, 141, 215, 237, 266, 293, 324 |
| 1 | 36 | IQ1_S × 3 | IQ3_XXS / IQ3_XXS / IQ3_S | 19, 140, 158, 313, 326, 346, 351 |
| 1 | 37 | IQ1_S / IQ1_S / IQ1_M | IQ3_XXS / IQ3_XXS / MXFP4 | 19, 38, 228, 234 |
| 1 | 38 | IQ1_S × 3 | IQ3_XXS × 3 | 10, 24, 70, 107, 118, 131, 148, 354 |
| 1 | 39 | IQ1_S × 3 | IQ3_XXS / IQ3_XXS / MXFP4 | 76, 180, 216, 258, 332, 349 |
<!-- /layers -->

## Verifica la mappa

L’[elenco dei layer](../../terminal/recipe/layers.csv) riporta gli ID e i formati. Per ogni esperto
modificato il Terminale scarica [tre intervalli di byte](../../terminal/recipe/experts-256g.csv) e
ne verifica le impronte SHA-256. La mappa mostra quali pesi sono installati. Durante la conversazione
il router può scegliere qualunque dei 384 ID di ogni layer.

Dalla cartella del repository puoi eseguire questo controllo anche senza GPU e senza scaricare il modello.

```sh
python3 terminal/tools/strata_experts.py --check
```

Il controllo confronta ogni ID e i suoi tre formati con i dati di download. Poi verifica la figura,
le due tabelle e la pagina interattiva. Ripeti il comando senza `--check` per rigenerarle.
