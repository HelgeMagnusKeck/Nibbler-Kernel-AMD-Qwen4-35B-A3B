# Benchmarks

The full numbers behind the [README](README.md), measured on one machine: a Radeon RX 6900 XT with 16 GB, Mesa's driver
RADV, a Ryzen 9 5950X with 64 GB of memory, and Ubuntu 26.04 with its desktop on the same card, which takes about 0.6 GB
of it. All speeds are tokens per second. The kernel is experimental: there are no figures for other cards.

**On this page:** [The tests](#the-tests) · [What was measured](#what-was-measured) · [Writing](#writing) ·
[Prefill](#prefill) · [Several requests at once](#several-requests-at-once) · [Pictures](#pictures) ·
[Other versions of the model](#other-versions-of-the-model) · [Against llama.cpp](#against-llamacpp) ·
[In short](#in-short)

## The tests

- **Writing:** new code, prose, a file returned with a small change, and thinking about a question.
- **Prefill:** a prompt that is new from its first token on, at seven lengths up to 212K tokens. Each has two facts hidden
  in it, at a seventh and at five sixths of its length, and the replies named both.
- **Several requests at once:** three requests sent at the same moment.
- **Pictures:** a screenshot of 1920 x 1080 and a short answer about it.

They are this kernel's own tests, not those of the Nibbler app's benchmark, so compare them only roughly with the other
kernels' figures. Temperature 0, one request at a time unless the test says otherwise. The speeds are the server's own
timings. `python3 tests/speed.py` measures writing on a running server.

## What was measured

This kernel in the Nibbler server.

- **The settings:** the standard options.
- **The model:** a 2-bit version (IQ2_XS) unless another is named. The version that `model.json` names for
  download has 3 bits; its speeds are [below](#other-versions-of-the-model).
- **Noise:** the same test differs by about 1 % from run to run.

## Writing

```
Writing     (█ = 5 tok/s)
  New code         █████████████████████████████ 144
  Prose            ████████████████████ 99
  A file, changed  ██████████████████████████████████████████████████████ 268
  A longer file    ████████████████████████████████████████████████████████████ 300
  Think            ████████████████████████████ 141
```

- **All of them together: 138,** the tokens by the time they took, without the longer file.
- **Without any drafts** the kernel writes 90 tokens per second.

## Prefill

Prefill is reading the prompt before the first token is written. The longer the prompt gets, the more each of its tokens
has to look through.

```
Prefill: reading a new prompt     (█ = 20 tok/s)
  3.3K tokens  ███████████████████████████████████████████████████████████████████████ 1,419
  6.7K tokens  ███████████████████████████████████████████████████████████████████ 1,348
  13K tokens   ██████████████████████████████████████████████████████████████ 1,243
  27K tokens   ████████████████████████████████████████████████████ 1,050
  55K tokens   ██████████████████████████████████████████ 830
  112K tokens  █████████████████████████████████ 667
  212K tokens  ██████████████████████████ 526
```

- **The longest takes 403 s.**
- **A conversation that goes on reads only what is new:** with 212K tokens in the cache, and after it had made room for
  another one, the whole reply was there after 1.2 s.

## Several requests at once

- **All requests together: about 128 with 3 at once.**

## Pictures

| From the request to the end of a short answer | |
| --- | ---: |
| encoder on the card | **3.4 s**, 1.7 s of them for the encoder |
| encoder on the processor | **21.5 s** |

A picture that was read before costs nothing again as long as it is in the cache of pictures.

## Other versions of the model

| | IQ2_XS | GSQ-RCO IQ3_XXS | UD-Q4_K_XL |
| --- | ---: | ---: | ---: |
| options | none | none | `--cpu-layers 20 --vision off --context 32768` |
| context | 225,280 | 125,952 | 32,768 |
| new code | 144 | 129 | 37 |
| prose | 99 | 88 | 25 |
| a file returned with a small change | 268 | 250 | 60 |
| thinking about a question | 141 | 136 | 38 |
| all of them | 138 | 125 | 35 |
| reading 4,000 tokens | 1,420 | 1,460 | 356 |

The context without `--context` is what the card has free at that moment, so it differs by some thousand tokens from
start to start.

## Against llama.cpp

llama.cpp's own server with the same file, the same drafts from the model's draft layer and the picture encoder on the
card too.

| Test | llama-server | this kernel |
| --- | ---: | ---: |
| new code | 125 | **144** |
| prose | 93 | **99** |
| a file returned with a small change | 162 | **268** |
| a longer file returned with a small change | 278 | **300** |
| thinking about a question | 127 | **141** |
| **the tests together** | **119** | **138** |
| prefill of 6.7K tokens | 1,332 | **1,348** |
| prefill of 27K tokens | **1,087** | 1,050 |

- **Writing is 6 to 65 % faster,** most where a file comes back with changes.
- **Reading is about the same:** both use llama.cpp's own code for it.

## In short

- **RX 6900 XT, 2-bit version:** new code at 144, prose at 99, a changed file returned at 268 to 300; prompts read at 1,419
  to 1,050 up to 27K tokens and at 667 at 112K.
- **3-bit version:** new code at 129, prose at 88, a changed file at 250.
