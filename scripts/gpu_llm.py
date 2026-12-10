"""The grader on a rented GPU.

On the Mac the model runs inside our own Python program (see LLM in common.py).
On the GPU it runs behind a server called vLLM, which can answer many requests
at once. This file is the small client that talks to that server. It offers the
same two things the Mac version does:

    chat(messages, max_tokens)              -> the reply text
    chat_with_levels(messages, max_tokens)  -> the reply text, plus the fine score
                                               levels read from the model's chances

Start the server first with:  bash scripts/gpu_serve.sh
Uses only the standard library, so it needs nothing installed.
"""

import copy
import json
import math
import time
import urllib.error
import urllib.request

BASE_MODEL = "Qwen/Qwen3.5-9B"
DIGITS = [str(k) for k in range(1, 10)]
# In this model's vocabulary the digits "1" to "9" are pieces number 16 to 24.
DIGIT_IDS = list(range(16, 25))
# For promises we also need "0", which is piece number 15. A number such as 0.25 is
# written as four pieces: "0", ".", "2", "5" (checked on the server, Dec 1).
ALL_DIGITS = [str(k) for k in range(10)]
ALL_DIGIT_IDS = list(range(15, 25))


class GpuLLM:
    def __init__(self, url="http://127.0.0.1:8000/v1", model=BASE_MODEL):
        self.url = url
        self.model = model

    def with_model(self, name):
        """The same server, but asking a different model on it (for example the trained adapter)."""
        other = copy.copy(self)
        other.model = name
        return other

    def _post(self, body):
        data = json.dumps(body).encode("utf-8")
        last = None
        for attempt in range(6):
            try:
                req = urllib.request.Request(self.url + "/chat/completions", data=data,
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=600) as resp:
                    return json.loads(resp.read())
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}: {e.read()[:300]!r}"
                if e.code < 500:            # our request is wrong; trying again will not help
                    raise RuntimeError(last)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last = str(e)
            time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"the model server did not answer: {last}")

    def _body(self, messages, max_tokens):
        return {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,                                     # always the most likely next piece
            "seed": 0,
            "chat_template_kwargs": {"enable_thinking": False},   # answer directly, no hidden scratch work
        }

    def chat(self, messages, max_tokens):
        reply = self._post(self._body(messages, max_tokens))
        return (reply["choices"][0]["message"]["content"] or "").strip()

    def chat_with_levels(self, messages, max_tokens):
        """Reply text, and for every score digit in it the average level weighted by the model's chances."""
        body = self._body(messages, max_tokens)
        body["logprobs"] = True
        body["logprob_token_ids"] = DIGIT_IDS      # ask for the chances of exactly the nine digits
        try:
            reply = self._post(body)
        except RuntimeError:
            # An older server does not know that field. Ask for the 20 most likely pieces instead.
            del body["logprob_token_ids"]
            body["top_logprobs"] = 20
            reply = self._post(body)

        choice = reply["choices"][0]
        text = (choice["message"]["content"] or "").strip()
        written, expected = "", []
        for piece in choice["logprobs"]["content"]:
            token = piece["token"]
            # A score digit is a digit written right after a key, as in  "Syntax": 6
            if token.strip() in DIGITS and written.rstrip().endswith('":'):
                chances = {}
                for alt in piece.get("top_logprobs", []):
                    d = alt["token"].strip()
                    if d in DIGITS:
                        chances[d] = chances.get(d, 0.0) + math.exp(alt["logprob"])
                total = sum(chances.values())
                if total > 0:
                    expected.append(sum(int(d) * c for d, c in chances.items()) / total)
            written += token
        return text, expected

    def chat_with_numbers(self, messages, max_tokens, key="promised_gain"):
        """Reply text, and for every number written after the given key its weighted average.

        The model writes a promise such as 0.25 as separate pieces: 0 . 2 5. At each
        digit it had chances for all ten digits. Instead of only the digit it wrote,
        we take the average digit weighted by those chances, and put the number back
        together: units + tenths / 10 + hundredths / 100. Example: tenths "2" at 60%
        and "1" at 40% is 1.6 tenths, so 0.16 before the hundredths are added.
        (The chances for a later digit are the ones the model had after the digits
        it really wrote before it. The tenths carry almost all of the value.)

        Returns one entry per place the key appears, in order: a number, or None
        when what followed the key was not a plain number.
        """
        body = self._body(messages, max_tokens)
        body["logprobs"] = True
        body["logprob_token_ids"] = ALL_DIGIT_IDS
        try:
            reply = self._post(body)
        except RuntimeError:
            del body["logprob_token_ids"]
            body["top_logprobs"] = 20
            reply = self._post(body)

        choice = reply["choices"][0]
        text = (choice["message"]["content"] or "").strip()

        def average_digit(piece):
            chances = {}
            for alt in piece.get("top_logprobs", []):
                d = alt["token"].strip()
                if d in ALL_DIGITS:
                    chances[d] = chances.get(d, 0.0) + math.exp(alt["logprob"])
            total = sum(chances.values())
            return sum(int(d) * c for d, c in chances.items()) / total if total > 0 else float(piece["token"].strip())

        marker = f'"{key}":'
        written, values = "", []
        state, value, place = None, 0.0, 0.1      # state: None, "units" or "decimals"
        for piece in choice["logprobs"]["content"]:
            token = piece["token"]
            bare = token.strip()
            if state is None:
                tail = written.rstrip()
                after_key = tail.endswith(marker)
                # Now and then the grader writes the number in quotes:  "promised_gain": "0.25"
                after_quote = tail.endswith('"') and tail[:-1].rstrip().endswith(marker)
                if (after_key or after_quote) and bare != "":
                    if bare in ALL_DIGITS:
                        state, value, place = "units", average_digit(piece), 0.1
                    elif after_key and bare == '"':
                        pass                      # the opening quote: the first digit comes next
                    else:
                        values.append(None)       # a word, a minus sign ...: not a number we can read
            elif state == "units":
                if bare == ".":
                    state = "decimals"
                elif bare in ALL_DIGITS:          # a number of 10 or more: not a promise we can use
                    value = value * 10 + average_digit(piece)
                else:
                    values.append(value)
                    state = None
            else:
                if bare in ALL_DIGITS:
                    if place > 0.005:             # tenths and hundredths; further digits are ignored
                        value += average_digit(piece) * place
                    place /= 10
                else:
                    values.append(value)
                    state = None
            written += token
        if state is not None:
            values.append(value)
        return text, values
