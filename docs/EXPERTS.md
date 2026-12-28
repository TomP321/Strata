# Which experts changed?

[Italiano](lang/ESPERTI.it.md) · [Install](INSTALL.md) · [The model](ORCAROUTER.md) · [Hardware](hardware/README.md) · [Optimizations](optimizations/README.md)

An expert has a layer and an ID. **L7/337** is expert 337 in layer 7. Its three matrices went from
IQ1_S to **IQ2_S, IQ2_S and IQ3_XXS**. Looking up 337 in another layer gives you another set of weights.

![Each row is a layer. Green marks show routed experts from Mix-256G. The shared expert is in amber.](media/expert-map.svg)

Read a row from left to right. **L** is the layer. **S** is the shared expert, which runs for every
token. The remaining columns are the routed IDs, 0 to 383. The number at the right counts the green
marks. The F32 router still chooses six IDs per token. DSpark has its own three blocks outside this map.

**Look up any ID.** Download [experts.html](experts.html) and open it in a browser. It works offline.
Choose a layer and enter an ID. Select **Changed IDs only** to keep just the green entries.
**Shared** shows the matrices used on every token. The address ends in the layer and ID, for example
`#L7/337`. The table below works directly on GitHub.

## How to read the markers

The **blue diamonds** mark 11 IDs selected from AI development questions and Python code.
The **purple dots** mark 10 from questions on recognizing threats and protecting systems.
The **brown squares** mark 51 from two Python code reviews. All 51 use MXFP4 for gate, up and down.
For example, **L25/293** used IQ1_S, IQ1_S and IQ2_XXS. Ten of the 51 had an IQ2_XXS down matrix.

The **red triangles** mark six IDs used often in both reviews and in two requests to write a
Transformer. All six used IQ1_S for all three matrices. For example, **L20/19** now uses IQ3_XXS
for gate and up and MXFP4 for down.

These 78 IDs are part of the 398 selected experts. The [samples](optimizations/README.md#choosing-the-experts)
tell us where we saw an ID often. The same expert can help with other tasks.

<!-- groups -->
- **AI · 11** L9/150, L14/256, L26/63, L27/363, L28/352, L30/2, L32/221, L33/198, L33/306, L34/65, L35/215.
- **SEC · 10** L6/309, L16/26, L17/146, L21/304, L22/288, L24/140, L25/362, L33/207, L33/228, L34/287.
- **Code · 51** L24/2, L24/183, L24/225, L24/237, L24/262, L24/367, L25/111, L25/211, L25/288, L25/293, L26/37, L26/93, L26/204, L26/206, L26/228, L26/309, L26/333, L27/3, L27/101, L27/148, L27/250, L27/285, L27/362, L27/368, L28/141, L28/249, L28/262, L28/296, L28/330, L28/334, L29/116, L29/160, L29/171, L29/258, L29/308, L29/318, L29/347, L29/376, L30/48, L30/95, L30/112, L30/209, L30/233, L30/355, L32/19, L32/29, L32/90, L32/234, L32/303, L32/309, L32/325.
- **Freq. · 6** L2/315, L3/325, L4/156, L11/35, L14/146, L20/19.
<!-- /groups -->

## Formats by layer

The three formats are in **gate / up / down** order. A single format followed by × 3 applies to all
three matrices. Only the listed IDs use the Mix-256G column. All other IDs keep the Mix-128G column.

| Shared expert | gate | up | down |
| --- | --- | --- | --- |
| Mix-128G | Q5_K | Q5_K | Q5_K |
| In use in all 40 layers | Q6_K | Q8_0 | Q6_K |

<!-- layers -->
| GPU | Layer | Mix-128G | Mix-256G | ID |
| ---: | ---: | --- | --- | --- |
| 0 | 0 | IQ1_S × 3 | IQ2_S / IQ2_S / IQ3_XXS | 91, 110, 321, 324 |
| 0 | 1 | IQ1_S × 3 | IQ2_S / IQ2_S / IQ3_XXS | 136, 150, 213, 217 |
| 0 | 2 | IQ1_S × 3 | IQ2_S / IQ2_S / IQ3_XXS | 37, 93, 139, 154, 228, 268, 315, 375 |
| 0 | 3 | IQ1_S × 3 | IQ2_S / IQ2_S / IQ3_XXS | 26, 148, 167, 224, 226, 325, 330, 349 |
| 0 | 4 | IQ1_S × 3 | IQ3_XXS / IQ3_XXS / IQ2_S | 23, 66, 156, 195, 221, 278 |
| 0 | 5 | IQ1_S × 3 | IQ3_XXS × 3 | 25, 37, 40, 93, 136, 187, 304, 305, 315, 369 |
| 0 | 6 | IQ1_S × 3 | IQ2_S / IQ2_S / IQ3_XXS | 5, 51, 72, 79, 120, 125, 159, 162, 251, 255, 257, 309, 333 |
| 0 | 7 | IQ1_S × 3 | IQ2_S / IQ2_S / IQ3_XXS | 7, 19, 44, 123, 157, 164, 211, 250, 263, 337 |
| 0 | 8 | IQ1_M / IQ1_M / IQ1_S | IQ3_XXS / IQ3_XXS / IQ2_S | 14, 29, 67, 164, 178, 186, 222, 229, 248, 320, 350 |
| 0 | 9 | IQ1_S × 3 | IQ3_XXS × 3 | 66, 77, 107, 134, 150, 168, 197, 258, 263, 266, 285, 302, 308 |
| 0 | 10 | IQ1_S × 3 | IQ3_XXS × 3 | 127, 146, 162, 165, 251, 253, 284, 292, 296, 324, 339 |
| 0 | 11 | IQ1_S × 3 | IQ3_XXS × 3 | 35, 50, 73, 98, 99, 178, 196, 233, 294, 333 |
| 0 | 12 | IQ1_S × 3 | IQ3_XXS × 3 | 73, 139, 151, 214, 261, 376 |
| 0 | 13 | IQ1_S × 3 | IQ3_XXS / IQ3_XXS / IQ3_S | 89, 139, 157, 258, 282 |
| 0 | 14 | IQ1_S × 3 | IQ3_XXS × 3 | 18, 146, 185, 235, 256, 291, 368, 375 |
| 0 | 15 | IQ1_S × 3 | IQ3_XXS / IQ3_XXS / MXFP4 | 4, 34, 61, 66, 192, 272, 326, 347 |
| 0 | 16 | IQ1_S × 3 | IQ3_XXS × 3 | 20, 26, 46, 97, 111, 212, 245, 263, 300, 304, 370 |
| 0 | 17 | IQ1_S × 3 | IQ3_XXS / IQ3_XXS / IQ3_S | 36, 55, 67, 146, 161, 197, 212, 220, 275, 329, 360, 370 |
| 0 | 18 | IQ1_S × 3 | IQ3_XXS × 3 | 34, 91, 97, 117, 147, 267, 375 |
| 0 | 19 | IQ1_S / IQ1_S / IQ1_M | IQ3_XXS × 3 | 10, 128, 194, 264, 285 |
| 1 | 20 | IQ1_S × 3 | IQ3_XXS / IQ3_XXS / MXFP4 | 19, 42, 51, 94, 143, 196, 279, 280, 282, 307 |
| 1 | 21 | IQ1_M / IQ1_M / IQ1_S | IQ3_XXS / IQ3_XXS / IQ3_S | 4, 15, 62, 89, 151, 177, 208, 211, 251, 304, 327, 366, 367 |
| 1 | 22 | IQ1_S × 3 | IQ3_XXS / IQ3_XXS / IQ3_S | 52, 121, 131, 158, 277, 288, 342, 373, 377 |
| 1 | 23 | IQ1_S × 3 | IQ3_S / IQ3_S / MXFP4 | 60, 81, 97, 152, 171, 205, 358, 373 |
| 1 | 24 | IQ1_S × 3 | MXFP4 × 3 | 2, 10, 12, 47, 57, 138, 139, 140, 176, 183, 225, 237, 262, 326, 332, 367, 383 |
| 1 | 25 | IQ1_S / IQ1_S / IQ2_XXS | MXFP4 × 3 | 7, 45, 67, 111, 211, 231, 260, 288, 293, 321, 323, 347, 359, 362 |
| 1 | 26 | IQ1_S / IQ1_S / IQ1_M | MXFP4 × 3 | 37, 63, 93, 116, 134, 136, 204, 206, 228, 262, 265, 276, 309, 333, 341 |
| 1 | 27 | IQ1_S × 3 | MXFP4 × 3 | 3, 69, 77, 89, 101, 105, 148, 250, 264, 285, 362, 363, 368 |
| 1 | 28 | IQ1_M / IQ1_M / IQ2_XXS | MXFP4 × 3 | 11, 38, 44, 101, 141, 175, 181, 213, 249, 262, 296, 330, 332, 334, 348, 352, 367 |
| 1 | 29 | IQ1_S × 3 | MXFP4 × 3 | 9, 55, 72, 75, 103, 116, 160, 171, 187, 225, 258, 289, 308, 318, 347, 376 |
| 1 | 30 | IQ1_S / IQ1_S / IQ1_M | MXFP4 × 3 | 2, 48, 95, 99, 110, 112, 137, 161, 171, 209, 233, 263, 355, 356, 379 |
| 1 | 31 | IQ1_M / IQ1_M / IQ1_S | IQ3_XXS / IQ3_XXS / MXFP4 | 19, 40, 52, 88, 141, 229, 276, 287, 312, 360, 372, 376 |
| 1 | 32 | IQ1_S × 3 | MXFP4 × 3 | 19, 29, 56, 90, 122, 193, 201, 221, 234, 248, 283, 303, 309, 325 |
| 1 | 33 | IQ1_S / IQ1_S / IQ2_XXS | IQ3_XXS / IQ3_XXS / MXFP4 | 13, 16, 134, 161, 169, 198, 207, 228, 274, 306, 339, 359 |
| 1 | 34 | IQ1_S × 3 | MXFP4 / MXFP4 / IQ3_S | 65, 69, 73, 120, 162, 178, 235, 287 |
| 1 | 35 | IQ1_S × 3 | IQ3_XXS × 3 | 59, 61, 70, 89, 141, 215, 237, 266, 293, 324 |
| 1 | 36 | IQ1_S × 3 | IQ3_XXS / IQ3_XXS / IQ3_S | 19, 140, 158, 313, 326, 346, 351 |
| 1 | 37 | IQ1_S / IQ1_S / IQ1_M | IQ3_XXS / IQ3_XXS / MXFP4 | 19, 38, 228, 234 |
| 1 | 38 | IQ1_S × 3 | IQ3_XXS × 3 | 10, 24, 70, 107, 118, 131, 148, 354 |
| 1 | 39 | IQ1_S × 3 | IQ3_XXS / IQ3_XXS / MXFP4 | 76, 180, 216, 258, 332, 349 |
<!-- /layers -->

## Check the map

The [layer list](../terminal/recipe/layers.csv) gives each ID and format. The Terminal downloads the
[three matrix ranges](../terminal/recipe/experts-256g.csv) for each changed expert and checks their
SHA-256 digests. The map describes which weights are installed. During a conversation, the router
can select any of the 384 IDs in a layer.

From the checkout, run this check without a GPU or a model download.

```sh
python3 terminal/tools/strata_experts.py --check
```

The check compares each ID and its three formats with the download plan, then checks the diagram,
both tables and the offline viewer. Run the same command without `--check` to redraw them.
