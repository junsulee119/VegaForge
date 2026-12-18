# Archive scope and credits

VegaForge is an independent record of experiments by [junsulee119](https://github.com/junsulee119). The results are specific to the documented hardware, software and workloads. This archive is unaffiliated with the upstream projects.

* The vLLM tests used a local derivative of [KIntegrated/vllm-gfx906-mobydick](https://github.com/KIntegrated/vllm-gfx906-mobydick/tree/524ac6f2d6668f12e844d1ae11a71bf33b20fce0), based on [vLLM](https://github.com/vllm-project/vllm). The quantization source credits [ExLlamaV2](https://github.com/turboderp/exllamav2) and [GPTQ-for-LLaMa](https://github.com/qwopqwop200/GPTQ-for-LLaMa).
* The historical C4 patch adds experimental four-row kernels and dispatch to generated HIP. The later probe changes scheduling and dispatch in a different revision. The direct FP16 attention work uses an independent paged implementation informed by [llama.cpp](https://github.com/ggml-org/llama.cpp). The verification patch extends it to multiple rows.
* Early experiments evaluated [HipFire](https://github.com/warpfront/hipfire/tree/ad10b3d97cedc8ac156c2e8bc2f2e21735ce4de6) by Kaden Schutt and contributors and llama.cpp. The hardware and engine comparisons include different weight formats. No models, firmware, full upstream trees or vendor tools are redistributed here.
* The vLLM fork's [Apache License 2.0](code/Apache-2.0.txt) is included for the applicable upstream material. Existing source notices remain in place. No blanket license is specified for the entire archive.

The public export, report text, offline verification tools and follow-up port were prepared with AI assistance from Codex using the project records. The follow-up port has only host-side validation. The reported GPU results predate that port.
