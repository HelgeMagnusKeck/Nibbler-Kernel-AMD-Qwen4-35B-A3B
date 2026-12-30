"""run.py - runs the kernel's tests: those without a GPU at the same time, those with one after the other.

usage: python tests/run.py cpu|gpu [--bin <folder with the programs>] [--only name,name]

cpu   reads the headers of the model's files and its tokenizer. Seconds.
gpu   loads the model several times. About five minutes in all; nothing else should use the card.

NIBBLER_MODEL_DIR names the folder with the model (tests/devdirs.h). The programs come from the target qwen4_amd_tests.
"""
import argparse, os, pathlib, subprocess, sys, time

HERE = pathlib.Path(__file__).resolve().parent
CPU = {
    "text": ["text_tests", "engine", "reference", "properties"],
    "chat": ["chat_tests", "goldens", "cases", "parser", "media", "names"],
    "parts": ["parts_tests"],
    "kernel": ["kernel_tests"],
    "sizes": ["sizes"],
}
GPU = {part: ["engine_tests", part] for part in ("drafts", "cache", "together", "rules", "pictures", "cpu", "reopen", "memory")}

p = argparse.ArgumentParser()
p.add_argument("kind", choices=["cpu", "gpu"])
p.add_argument("--bin", type=pathlib.Path, default=HERE.parents[2] / "build" / "main" / "bin")
p.add_argument("--only", default="")
a = p.parse_args()
if not os.environ.get("NIBBLER_MODEL_DIR"):
    sys.exit("run.py: NIBBLER_MODEL_DIR must name the folder with the model")
tests = CPU if a.kind == "cpu" else GPU
if a.only:
    tests = {n: tests[n] for n in a.only.split(",")}
logs = a.bin.resolve() / "qwen4_amd-logs"
logs.mkdir(exist_ok=True)


def begin(name):
    program, *rest = tests[name]
    log = open(logs / f"{name}.log", "w+", encoding="utf-8", errors="replace")
    return subprocess.Popen([a.bin.resolve() / f"qwen4_amd_{program}", *rest], stdout=log, stderr=subprocess.STDOUT, cwd=HERE.parent), log, time.time()


def end(name, process, log, started):
    code = process.wait()
    log.seek(0)
    lines = log.read().splitlines()
    log.close()
    print(f"{name}: {'passed' if code == 0 else f'FAILED (exit code {code})'}  {time.time() - started:.0f} s", flush=True)
    for line in lines[-2:] if code == 0 else [l for l in lines if "FAIL" in l][-10:] + lines[-5:]:
        print("    " + line[:200], flush=True)
    return code != 0


start = time.time()
if a.kind == "cpu":
    failed = sum(end(n, *r) for n, r in [(n, begin(n)) for n in tests])
else:
    failed = sum(end(n, *begin(n)) for n in tests)
print(f"{len(tests) - failed} of {len(tests)} tests passed in {time.time() - start:.0f} s; their output: {logs}")
sys.exit(1 if failed else 0)
