<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../app/host/public/brand/strata-lockup-dark.svg">
    <img src="../../app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Esegui DeepSeek V4.1 Flash sul tuo computer.</h3>
<p align="center">Chat, codice e immagini, in locale.</p>

<p align="center">
  <a href="#modello">Modello</a> · <a href="#installazione"><b>Installazione</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#strumenti">Strumenti</a> · <a href="#guida">Guida</a>
</p>

<p align="center"><sub><a href="../../README.md">English</a> · <b>Italiano</b></sub></p>

**Un modello su due schede da 16 GiB.** Questa versione indipendente di [Strata](https://github.com/Niko1221/Strata)
esegue DeepSeek-V4.1-Flash-1214. Il Terminale usa gli Engram originali e legge le immagini sulla prima GPU.

## Modello

| File | Formato | Spazio |
| --- | --- | ---: |
| **DeepSeek-V4.1-Flash-1214** | GSQ-RCO IQ2_XXS · 5 GGUF | 129,27 GiB |
| **Engram originali** | MXFP8 · 2 safetensors | 189,13 GiB |
| **Visione** | BF16 · 1 proiettore | 0,91 GiB |

In tutto sono 342,85 GB. Una sessione, 1.048.576 token di contesto e fino a 393.216 token fra ragionamento
e risposta, entro lo spazio lasciato dal prompt. Ragionamento **Max**, MTP spento.

[La ricetta](../../terminal/recipe/deepseek-1214.json) · [I 40 layer](../../terminal/recipe/layers.csv) · [File e impronte SHA-256](../../terminal/recipe/weights.json)

### DeepSeek-V4.1-Flash-1214 Abliterated · OrcaRouter

**Mix-128G** occupa **210,05 GiB** per cinque file GGUF e il suo proiettore BF16. Il secondo file contiene
la tabella Engram IQ4_NL. Gli esperti instradati usano in media 1,59 bit per peso. Gli esperti condivisi
usano Q5_K.

La [guida a Mix-128G](ORCAROUTER.it.md) descrive i file, i 40 layer e le verifiche CUDA sulle due schede
con una build locale separata. I comandi di installazione qui sotto usano la ricetta GSQ-RCO.

[Scheda del modello](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF) · [Impronte SHA-256](../orcarouter-mix-128g.sha256)

## Installazione

Su Linux x86-64, prepara [gli strumenti di compilazione](../INSTALL.md#what-you-need) e apri un terminale.

```sh
git clone https://github.com/TomP321/Strata.git
cd Strata
./setup.sh
```

Se hai già i file, imposta `STRATA_MODEL_DIR` sul percorso della cartella che contiene i cinque GGUF e il proiettore.
I due file Engram vanno nella sottocartella `engram/`. Per scaricare i pesi da zero, usa
`terminal/.venv/bin/python terminal/tools/strata_weights.py --download`.

```sh
terminal/strata check
terminal/strata serve
```

Apri [la chat](http://127.0.0.1:8080/) o esegui `terminal/strata-chat` in un secondo terminale.
Con `/immagine percorso` alleghi una foto. Con `/aiuto` vedi gli altri comandi.
Puoi anche [avviare tutto con strata-chat](../INSTALL.md#start-with-strata-chat).

## Hardware

La macchina di prova monta un Threadripper 1920X, 128 GiB di RAM, un NVMe da 512 GB e due RTX 4060 Ti da 16 GiB.
Leggi [come abbiamo ottimizzato il motore](OPTMIZATION.it.md) per questa configurazione.

Sul prossimo sistema, con un solo Xeon E5-2680 v4, distribuisci i 128 GB di DDR4-2133 su quattro canali e usa due
slot collegati alla CPU ad almeno ×8 ciascuno. Parti da 12 thread e confrontali con 14 a parità di carico.
La [guida allo Xeon](../XEON_E5_2680_V4.md) spiega come controllare i collegamenti e la topologia NUMA.

## Strumenti

Per OpenCode usa `http://127.0.0.1:8080/v1` e `deepseek-v4.1-flash-gsq-rco-iq2_xxs`.
L'installazione lascia intatte le impostazioni del client.

## Guida

[Cosa abbiamo imparato](LEZIONI.it.md) · [Installazione](../INSTALL.md) · [Crediti](../../NOTICE.md) · [Licenza MIT](../../LICENSE)
