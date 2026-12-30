<h1><img src="docs/readme/title.svg" width="799" height="56" alt="Nibbler Kernel, Qwen4-35B-A3B on AMD (Experimental). Vulkan engine for the Nibbler server, with llama.cpp · Radeon RX 6900 XT · Linux · GGUF"></h1>

**Kernel for the [Nibbler Server](https://github.com/HelgeMagnusKeck/Nibbler).** Runs Qwen4-35B-A3B on AMD Radeon cards
with 16 GB, on Linux. **Experimental.**

<p align="center">
  <img src="docs/readme/stats.svg" alt="Nibbler kernel for Qwen4-35B-A3B on AMD Radeon cards, experimental: Qwen4 GGUF 35B A3B in 2, 3 or 4 bits; RX 6900 XT 16 GB gfx1030, Linux; RX 6000 and newer gfx103x, gfx11xx, gfx12xx; Experimental made for one graphics card. Speeds: 300 tok/s returning a longer file, changed (268 for a short one); 144 tok/s writing new code, one request (129 with the 3-bit version); 141 tok/s thinking about a question (136 with the 3-bit version); 99 tok/s writing prose (88 with the 3-bit version); 1,419 tok/s prefill of a 3.3K prompt (1,050 at 27K, 667 at 112K); 138 tok/s over all writing tests (llama-server: 119). Qwen4-35B-A3B: 225K context, 2 bits (on a card with 16 GB); 126K context, 3 bits (on a card with 16 GB)" width="100%">
</p>

<div align="center">

<sub>Speeds of a Radeon RX 6900 XT with the 2-bit version of the model ([BENCHMARKS.md](BENCHMARKS.md)).
The 3-bit version, the one `model.json` names for download, is about a tenth slower.</sub>

</div>

> **This kernel is experimental.** It is made for and measured on one graphics card, the RX 6900 XT (`gfx1030`). It also
> starts on other cards from the RX 6000 series on (`gfx103x`, `gfx11xx`, `gfx12xx`); nobody has measured it there.
> There is no version for Windows.

This kernel lets the Nibbler server (the repository Nibbler) run Qwen4-35B-A3B on a Radeon graphics card. The model is a
GGUF file; llama.cpp computes it through Vulkan, and everything around that is the kernel's own: the chat format, drafts,
the cache of conversations, sampling, and a plan of the memory that keeps the card from overflowing.

## Build

The kernel is built in a work tree of the server, from a clone in `kernels/qwen4_amd`. It needs GCC 14 or newer, CMake,
Ninja and the Vulkan SDK (or the packages `libvulkan-dev`, `glslc` and `spirv-headers`):

```
export VULKAN_SDK=<folder of the SDK, with include/ and lib/ in it>
./build.sh main kernels=qwen4_amd
```

The result is `build/main/bin/kernels/qwen4_amd/kernel.so`. To run, a computer needs the driver `amdgpu`, which Linux
has, and the packages `libvulkan1` and `mesa-vulkan-drivers`.

## Model files

`--model` names a folder with one version of the model as GGUF, in one file or split in several. If the folder has more
than one version, `--file` names the one to load; of a split model it names the first part.

| Version | Card | With the standard options on 16 GB, about |
| --- | ---: | --- |
| GSQ-RCO IQ3_XXS from `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` | 13.5 GiB | 126,000 tokens of context, pictures read by the processor |
| a 2-bit version (IQ2_XS) | 11.3 GiB | 225,000 tokens of context, pictures read by the card |
| a 4-bit version (UD-Q4_K_XL from `unsloth/Qwen4-35B-A3B-GGUF`) | 23 GiB | only with `--cpu-layers 20`, at a quarter of the speed |

All versions share a second file of 11 GiB, a table of word sequences. It is not read into memory as a whole: the
processor looks up what it needs in the mapped file.

Pictures need the encoder `mmproj-F16.gguf` (0.9 GB, from `unsloth/Qwen4-35B-A3B-GGUF`), in the model's folder or in the
one above it. Without it the kernel takes text only.

`nibbler --model <folder> --plan` says what a start would take on this computer; `nibbler --help` lists the options.

## What it can do

Chat with the thinking levels off, low, high and xhigh; tool calls; grammars and JSON schemas; probabilities; pictures;
up to 262,144 tokens of context by itself and 1,048,576 on request; up to 8 requests at once.

- **Drafts** from the model's own draft layer, from the conversation and from the client's `prediction` make writing
  faster: a little for prose, 1.6 times for code, 3 times where a file is returned with changes. They change nothing
  else: at temperature 0 the reply is the same, token for token, whatever the settings for drafts are.
 
- **Conversations go on where they stopped.** A request reads only what is new. A conversation that has to make room for
  another moves to the system's memory and comes back from there.
- **The context is as large as the card allows.** Without `--context` the kernel takes what is free, less a reserve for
  the desktop.

It has no videos, no saved conversations on the disk and no record of the experts' routes.

It writes new code at 144 tokens per second, returns a changed file at 268 to 300, and reads a prompt of 7,000 tokens at
1,350 and one of 112,000 at 670, on an RX 6900 XT with the 2-bit version: [BENCHMARKS.md](BENCHMARKS.md).

## Read on

| Document | Tells |
| --- | --- |
| [NOTICES.md](NOTICES.md) | code by others |

## The folders

| Folder | Holds |
| --- | --- |
| `kernel/` | what the server sees: the descriptor, the options, the front, pictures, and the engine behind the server's interface |
| `text/`, `chat/` | the tokenizer; the chat format and the reader of replies |
| `model/` | the headers of GGUF files, and which files of a folder are the model |
| `media/`, `vision/` | the size a picture is read at; the picture encoder |
| `gpu/` | which card there is, how full its memory is, and the start of Vulkan |
| `engine/` | rounds, drafts, sampling, the rules of a reply, the conversation cache, the plan of the memory |
| `third_party/llama.cpp` | llama.cpp, unchanged; `tools/update_llama.sh` brings another version |

MIT license.
