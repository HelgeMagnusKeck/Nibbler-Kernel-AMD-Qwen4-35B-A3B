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

## Features

**Fast**

- **Drafts** from the model's own draft layer, from the conversation and from the client's `prediction`. They make writing a
  little faster for prose, 1.6 times for code and 3 times where a file is returned with changes.
- **A cache for conversations.** A request reads only what is new. A conversation that has to make room for another moves to
  the system's memory and comes back from there.
- **Up to 8 requests at once.**
- **A plan of the memory.** The kernel takes what is free on the card, less a reserve for the desktop, and never starts
  something that does not fit: a card that overflows reads seven times as slowly.

**Made for coding agents**

- **A context as large as the card allows:** about 225,000 tokens with the 2-bit version on 16 GB, 126,000 with the 3-bit
  version. By itself the kernel goes up to 262,144, on request to 1,048,576.
- **Thinking levels** off, low, high and xhigh.
- **Tool calls,** replies held to a grammar or a JSON schema, and the probabilities of tokens.
- **Pictures,** read by the card or by the processor. No videos.

It keeps no conversations on the disk and no record of the experts' routes. The server adds the rest: the OpenAI and
Anthropic APIs, the dashboard and the installer.

## Speed

Tokens per second on a Radeon RX 6900 XT with the 2-bit version of the model. llama.cpp is its own server, llama-server,
with the same file and drafts from the same draft layer.

```
Reading a prompt of 6.7K tokens     (█ = 40 tok/s)
  llama.cpp  █████████████████████████████████ 1,332
  Nibbler    ██████████████████████████████████ 1,348

Reading a prompt of 27K tokens     (█ = 40 tok/s)
  llama.cpp  ███████████████████████████ 1,087
  Nibbler    ██████████████████████████ 1,050

Writing new code     (█ = 5 tok/s)
  llama.cpp  █████████████████████████ 125
  Nibbler    █████████████████████████████ 144

Returning a file with a small change     (█ = 10 tok/s)
  llama.cpp  ████████████████ 162
  Nibbler    ███████████████████████████ 268

Writing prose     (█ = 5 tok/s)
  llama.cpp  ███████████████████ 93
  Nibbler    ████████████████████ 99
```

- **Writing is 6 to 65 % faster than with llama-server,** most where a file comes back with changes. Reading is about the
  same: both use llama.cpp's own code for it.
- **A long prompt takes its time:** one of 112,000 tokens is read at 667 tokens per second.
- **The 3-bit version,** the one that is downloaded, is about a tenth slower.

[BENCHMARKS.md](BENCHMARKS.md) has every test, the settings and the other versions of the model.

## Quality

To fit a card with 16 GB the model is used in 2 or 3 bits, less than the 4 bits of the kernel for NVIDIA. How good the
replies are depends first of all on the file you choose: the fewer bits, the further it is from the original model.

**We have not measured how far these versions are from Qwen's original.** What we know about the kernel:

- **It uses the model's file as it is.** No layer is stored in fewer bits than the file has.
- **The conversations are kept in 4 bits,** so that long ones fit. `--kv q8` and `--kv f16` keep them more exactly, with room
  for about half and a quarter as many tokens.
- **Drafts do not change what the model writes.** Without a temperature the reply is the same, token for token, however many
  drafts there are. Only with both kinds switched off (`--draft 0 --copy 0`) two nearly equal words can change places.
- **A conversation that comes back from the cache is exact:** the same part, read again from there, gives the same bits.
- **Long prompts are really read.** In prompts of 3,300 to 212,000 tokens two facts were hidden, and every reply named both.
- **For the closest replies take the version with the most bits your card can hold:** on 16 GB the 3-bit version. The 4-bit
  version runs there only at a quarter of the speed.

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
