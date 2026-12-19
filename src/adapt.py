"""Re-tokenize historical packs. Retain both halves of long rows."""

import json, sys
from tokenizer_v2 import TokenCounter

tc = TokenCounter()


def emit(s):
    if tc.count(s) >= 4096:
        cut = len(s) // 2
        emit(s[:cut])
        emit(s[cut:])
    else:
        print(json.dumps(dict(text=s), ensure_ascii=False))


for line in sys.stdin:
    emit(json.loads(line)["text"])
