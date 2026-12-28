# Credits

This is an independent build of [Strata](https://github.com/Niko1221/Strata/tree/715c2c3b1d19d4b87b1a930e20a3286d25765d11),
by Niko1221 and the Strata contributors. The Terminal, engine, README layout, Strata artwork and model icon
come from that revision. See the [MIT license](LICENSE). Strata and DeepSeek belong to their respective owners.

- The DeepSeek engine includes work from [Project Maya](engine/third_party/project-maya/NOTICE.md).
- Strata's CPU quantization code includes ports from [ggml in llama.cpp](https://github.com/ggml-org/llama.cpp/tree/3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml).
  See the [ggml license](engine/third_party/strata-ggml/LICENSE) and the notices in the source files.
- Setup installs Strata's shared HTTP library at the revision above. The web assets and their dependencies
  retain their own notices.
- [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) publishes the base model and the original MXFP8 Engram tables.
  [OrcaRouter](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF) publishes the
  Mix-128G weights, the selected Mix-256G matrices and the BF16 vision projector.
  [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) publishes the
  DSpark MXFP4 draft weights. Weights are a separate download under the terms on the model cards.
