"""Text to token ids and back, for the SmolLM2 example.

    python -I tools/smollm2_tokens.py encode tokenizer.json texts.json ids.json
    python -I tools/smollm2_tokens.py decode tokenizer.json ids.json texts.json

Both files are JSON lists, of strings and of lists of ids. It needs the
`tokenizers` package, which is not one of this project's dependencies: a
proof is about ids, and how a text becomes ids is outside it. Run it in an
environment of its own. The tokenizer's file is data from elsewhere, so run
Python with `-I`.
"""

import json
import sys

from tokenizers import Tokenizer


def main() -> None:
    way, tokenizer_file, source, target = sys.argv[1:]
    tokenizer = Tokenizer.from_file(tokenizer_file)
    with open(source) as f:
        items = json.load(f)
    if way == "encode":
        out = [tokenizer.encode(text, add_special_tokens=False).ids for text in items]
    elif way == "decode":
        out = [tokenizer.decode(ids, skip_special_tokens=False) for ids in items]
    else:
        raise SystemExit("the first argument is encode or decode")
    with open(target, "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
