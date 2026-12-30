"""speed.py - how fast a running server reads and writes, for comparing settings and servers. The same requests every time, at
temperature 0: new code, prose, a file returned with a small change, thinking about a question, and a long prompt.

usage: python tests/speed.py [http://127.0.0.1:8080] [--long <tokens of the long prompt, about>]

The numbers are the server's own ("timings" in its replies), so llama.cpp's llama-server can be measured too. One line per
request and a last one with all of them: tokens written by the time it took. Compare two settings in the order A B B A.
"""
import argparse, json, sys, time, urllib.request

p = argparse.ArgumentParser()
p.add_argument("server", nargs="?", default="http://127.0.0.1:8080")
p.add_argument("--long", type=int, default=8000)
a = p.parse_args()

CODE = '''class Inventory:
    """Keeps the number of pieces of every article."""

    def __init__(self):
        self.pieces = {}
        self.log = []

    def add(self, article, count):
        if count <= 0:
            raise ValueError("count must be positive")
        self.pieces[article] = self.pieces.get(article, 0) + count
        self.log.append(("add", article, count))

    def remove(self, article, count):
        if self.pieces.get(article, 0) < count:
            raise ValueError("not enough pieces of " + article)
        self.pieces[article] -= count
        if self.pieces[article] == 0:
            del self.pieces[article]
        self.log.append(("remove", article, count))

    def report(self):
        lines = []
        for article in sorted(self.pieces):
            lines.append(f"{article:20} {self.pieces[article]:6}")
        return "\\n".join(lines)
'''
LONG = "".join(f"Entry {i}: sensor {i * 7919 % 1000} measured {i * 31 % 40}.{i * 17 % 10} degrees at station {i * 104729 % 97}.\n"
               for i in range(a.long // 24))
CASES = [
    ("new code", 500, "off", "Write a Python class for a binary search tree with insert, delete, search and in-order traversal, with docstrings."),
    ("prose", 400, "off", "Write a story of about 300 words about a lighthouse keeper who finds a letter in a bottle."),
    ("changed file", 400, "off", f"Here is a file:\n\n```python\n{CODE}```\n\nReturn the whole file. The only change: rename the method report to summary."),
    ("thinking", 500, "high", "A train leaves at 9:40 and arrives at 13:05 after stops of 7, 12 and 4 minutes. Its speed between stops is 96 km/h. How far does it go?"),
    ("long prompt", 40, "off", LONG + "\nWhich station had entry 117? One short sentence."),
]


def ask(text, most, effort):
    body = {"messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": most, "cache_prompt": False,
            "reasoning_effort": effort, "chat_template_kwargs": {"enable_thinking": effort != "off"}}
    r = urllib.request.Request(a.server + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))["timings"]


ask("Hello", 8, "off")
tokens = ms = 0
for name, most, effort, text in CASES:
    t = ask(text, most, effort)
    drafts = f", {t['draft_n_accepted']} of {t['draft_n']} drafts kept" if t.get("draft_n") else ""
    print(f"{name:13} read {t['prompt_n']:6} at {t['prompt_per_second']:7.1f}/s, wrote {t['predicted_n']:4} at {t['predicted_per_second']:6.1f}/s{drafts}")
    if name != "long prompt":
        tokens, ms = tokens + t["predicted_n"], ms + t["predicted_ms"]
print(f"all           {tokens} tokens at {tokens * 1000 / ms:.1f}/s")
