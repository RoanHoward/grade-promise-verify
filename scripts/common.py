"""Shared pieces: the model, and the scorer (job A).

The scorer here is "the ruler". Every script uses this same code and the same
prompt files, so an essay is always scored in exactly the same way.
"""

import copy
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = "mlx-community/Qwen3.5-9B-4bit"
# The full-size copy for the Mac: the same weights the rented GPU ran (Qwen/Qwen3.5-9B, 16-bit).
# About 19 GB. The trained add-on was made for this size, so the trained demo uses it.
MODEL_FULL = "mlx-community/Qwen3.5-9B-bf16"
# The trained add-on in the Mac's format. Made by scripts/convert_adapter_mlx.py.
ADAPTER_MLX = ROOT / "adapters" / "promise_v1_mlx"
TRAITS = ["Overall", "Cohesion", "Syntax", "Vocabulary", "Phraseology", "Grammar", "Conventions"]
SIX = TRAITS[1:]   # the six language traits, without Overall

csv.field_size_limit(10**9)


def read_csv(path):
    with open(ROOT / path, newline="", encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))


def read_prompt(name):
    return (ROOT / "prompts" / name).read_text(encoding="utf-8").strip()


class LLM:
    """The local model. Temperature 0: the same input always gives the same output.

    LLM()                                   the small Mac copy, untrained (as before)
    LLM(MODEL_FULL)                         the full-size copy, untrained
    LLM(MODEL_FULL, adapter=ADAPTER_MLX)    the full-size copy with the trained add-on loaded

    With an add-on loaded there is still only ONE copy of the model in memory. The
    add-on is a switch: this object keeps it OFF, so it is exactly the untrained
    grader (the ruler). llm.trained() gives a second handle on the same model with the
    switch ON; that one writes the suggestions and promises. On the GPU the same split
    is made by GpuLLM.with_model("promise").
    """

    def __init__(self, model=MODEL, adapter=None):
        from mlx_lm import load
        from mlx_lm.sample_utils import make_sampler
        self._model, self.tokenizer = load(model, adapter_path=str(adapter) if adapter else None)
        self.sampler = make_sampler(temp=0.0)
        # Every layer the add-on touches, with the strength it was trained at.
        self._addon = [(m, m.scale) for _, m in self._model.named_modules() if hasattr(m, "lora_a")]
        if adapter and not self._addon:
            raise RuntimeError(f"the add-on at {adapter} did not attach to any layer")
        self.addon_on = False

    def trained(self):
        """The same model with the trained add-on switched on."""
        if not self._addon:
            raise RuntimeError("no add-on was loaded: use LLM(MODEL_FULL, adapter=ADAPTER_MLX)")
        other = copy.copy(self)
        other.addon_on = True
        return other

    @property
    def model(self):
        # Set the switch every time the model is used, so the two handles cannot mix.
        # Strength 0 adds exactly nothing, which leaves the untrained model.
        for layer, strength in self._addon:
            layer.scale = strength if self.addon_on else 0.0
        return self._model

    def chat(self, messages, max_tokens):
        from mlx_lm import generate
        # enable_thinking=False: the model answers directly, with no hidden scratch work.
        prompt = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
        reply = generate(self.model, self.tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=self.sampler)
        return reply.strip()

    def chat_with_numbers(self, messages, max_tokens, key="promised_gain"):
        """Reply text, and for every number written after the given key its weighted average.

        The Mac version of chat_with_numbers in gpu_llm.py, with the same steps. A promise
        such as 0.25 is written as four pieces: 0 . 2 5. At each digit we take the average
        digit weighted by the model's chances for all ten digits, and put the number back
        together: units + tenths / 10 + hundredths / 100.

        Returns one entry per place the key appears, in order: a number, or None when
        what followed the key was not a plain number.
        """
        import math
        from mlx_lm import stream_generate

        tok = self.tokenizer
        digit_ids = [tok.encode(str(k), add_special_tokens=False) for k in range(10)]
        if any(len(ids) != 1 for ids in digit_ids):
            raise RuntimeError("this tokenizer does not write each digit as one piece")
        digit_ids = [ids[0] for ids in digit_ids]
        stop_ids = set(getattr(tok, "eos_token_ids", None) or [])

        def average_digit(logprobs):
            chances = [math.exp(logprobs[i].item()) for i in digit_ids]
            return sum(d * c for d, c in zip(range(10), chances)) / sum(chances)

        prompt = tok.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
        marker = f'"{key}":'
        written, values = [], []
        state, value, place = None, 0.0, 0.1      # state: None, "units" or "decimals"
        for step in stream_generate(self.model, tok, prompt=prompt, max_tokens=max_tokens, sampler=self.sampler):
            if step.token in stop_ids:
                break
            bare = tok.decode([step.token]).strip()
            is_digit = step.token in digit_ids
            if state is None:
                tail = tok.decode(written).rstrip()
                after_key = tail.endswith(marker)
                # Now and then the grader writes the number in quotes:  "promised_gain": "0.25"
                after_quote = tail.endswith('"') and tail[:-1].rstrip().endswith(marker)
                if (after_key or after_quote) and bare != "":
                    if is_digit:
                        state, value, place = "units", average_digit(step.logprobs), 0.1
                    elif after_key and bare == '"':
                        pass                      # the opening quote: the first digit comes next
                    else:
                        values.append(None)       # a word, a minus sign ...: not a number we can read
            elif state == "units":
                if bare == ".":
                    state = "decimals"
                elif is_digit:                    # a number of 10 or more: not a promise we can use
                    value = value * 10 + average_digit(step.logprobs)
                else:
                    values.append(value)
                    state = None
            else:
                if is_digit:
                    if place > 0.005:             # tenths and hundredths; further digits are ignored
                        value += average_digit(step.logprobs) * place
                    place /= 10
                else:
                    values.append(value)
                    state = None
            written.append(step.token)
        if state is not None:
            values.append(value)
        return tok.decode(written).strip(), values


def parse_json(reply):
    """Pull the JSON object out of a reply. Returns None if there is none."""
    start, end = reply.find("{"), reply.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(reply[start:end + 1])
    except ValueError:
        return None


def parse_objects(reply, first_key):
    """Every small JSON object in a reply that starts with the given key.

    Used for lists of edits. It still works when a long reply was cut off
    part way, because each complete object is read on its own.
    """
    decoder = json.JSONDecoder()
    found, done_up_to = [], 0
    # An object may be written as {"old": ...} or with spaces and line breaks after the brace.
    for match in re.finditer(r'\{\s*"' + re.escape(first_key) + '"', reply):
        if match.start() < done_up_to:
            continue
        try:
            obj, done_up_to = decoder.raw_decode(reply, match.start())
            found.append(obj)
        except ValueError:
            pass   # cut off or broken: skip this one
    return found


# ---------- Job A: scoring ----------

def essay_message(topic, essay):
    return f"Topic: {topic}\n\nEssay:\n{essay}"


# The two score scales.
#
# "half" is the ruler used in every run up to Dec 1: scores from 1 to 5 in half points.
#
# "fine" is the same scale read more finely. The half-point scores 1, 1.5, 2 ... 5
# are renamed levels 1, 2, 3 ... 9, so every score is ONE digit. Just before the
# model writes that digit we can read how likely it thinks each of the nine levels
# is. The fine score is the average of the levels weighted by those chances, turned
# back into the 1 to 5 scale. Example: 60% on level 5 (= 3.0) and 40% on level 6
# (= 3.5) gives 3.2. The rubric, the example essays and the human scores are the same.
SCALES = {
    "half": {"prompt": "score_system.txt", "step": 0.5},
    "fine": {"prompt": "score_system_fine.txt", "step": 0.1},
}


# What the grader is told about the size of its promises.
#
# Up to Dec 1 the promise used the same steps as the score scale. From the overnight
# run of Dec 1 the GPU pipeline asks for steps of 0.05, always written with two
# decimals. Reason: most real gains are small, and with steps of 0.1 two thirds of
# them round to 0. Two decimals also mean every promise is written as the same four
# pieces (0 . 2 5), so the model's chances for each digit can be read (see
# chat_with_numbers in gpu_llm.py).
STEP_RULE = {
    "half": "Use steps of 0.5. Say 0 if the change is too small to move the score.",
    "fine": "Use steps of 0.1. Say 0 if the change is too small to move the score.",
}
PROMISE_RULE_005 = ("Use steps of 0.05 and always write two decimals, for example 0.00, 0.05, 0.10 or 0.25. "
                    "Say 0.00 if the change is too small to move the score.")


def step_rule(scale, promise_step=None):
    if promise_step is None:
        return STEP_RULE[scale]
    if abs(promise_step - 0.05) < 1e-9:
        return PROMISE_RULE_005
    raise ValueError(f"no promise rule written for steps of {promise_step}")


def suggest_system(design, scale, promise_step=None):
    """The system prompt the grader gets when it is asked for suggestions and promises."""
    return (read_prompt(f"dt_suggest_{design}.txt")
            .replace("{rubric}", read_prompt("rubric.md"))
            .replace("{step_rule}", step_rule(scale, promise_step)))


def to_level(score):
    """Half-point score (1 to 5) -> level (1 to 9)."""
    return int(round(2 * float(score) - 1))


def to_score(level):
    """Level (1 to 9, may be a fraction) -> score on the 1 to 5 scale."""
    return (level + 1) / 2


def fine_rubric():
    """The rubric with its five levels renamed 1, 3, 5, 7, 9. The wording is unchanged."""
    return re.sub(r"(?m)^- ([1-5]):", lambda m: f"- {2 * int(m.group(1)) - 1}:", read_prompt("rubric.md"))


def score_messages(topic, essay, use_examples=True, scale="half"):
    """System message (role + rubric + format), optional scored examples, then the essay."""
    fine = scale == "fine"
    rubric = fine_rubric() if fine else read_prompt("rubric.md")
    system = read_prompt(SCALES[scale]["prompt"]).replace("{rubric}", rubric)
    messages = [{"role": "system", "content": system}]
    if use_examples:
        for ex in json.loads(read_prompt("score_examples.json")):
            shown = {t: to_level(s) for t, s in ex["scores"].items()} if fine else ex["scores"]
            messages.append({"role": "user", "content": essay_message(ex["topic"], ex["essay"])})
            messages.append({"role": "assistant", "content": json.dumps(shown)})
    messages.append({"role": "user", "content": essay_message(topic, essay)})
    return messages


def parse_scores(reply, step=0.5):
    """The seven scores from a reply, snapped to the scale's step. None if not usable."""
    data = parse_json(reply)
    try:
        scores = {t: float(data[t]) for t in TRAITS}
    except (ValueError, KeyError, TypeError):
        return None
    if any(s < 1 or s > 5 for s in scores.values()):
        return None
    return {t: round(round(s / step) * step, 2) for t, s in scores.items()}


def score_essay(llm, topic, essay, use_examples=True, scale="half"):
    if scale == "fine":
        return score_essay_fine(llm, topic, essay, use_examples)
    reply = llm.chat(score_messages(topic, essay, use_examples, scale), max_tokens=120)
    return parse_scores(reply, SCALES[scale]["step"]), reply


def score_essay_fine(llm, topic, essay, use_examples=True):
    """Score on the fine scale. Returns (scores on the 1 to 5 scale to two decimals, raw reply).

    The model still answers at temperature 0, so the same essay always gets the same
    fine scores. Each trait's score is conditioned on the levels it already wrote for
    the traits before it.
    """
    import math

    # On the rented GPU the model sits behind a server. That client reads the level
    # chances itself (see scripts/gpu_llm.py); the sum below is the same either way.
    if hasattr(llm, "chat_with_levels"):
        reply, expected = llm.chat_with_levels(score_messages(topic, essay, use_examples, "fine"), max_tokens=120)
        data = parse_json(reply)
        if not isinstance(data, dict) or list(data.keys()) != TRAITS or len(expected) != len(TRAITS):
            return None, reply
        return {t: round(to_score(e), 2) for t, e in zip(TRAITS, expected)}, reply

    from mlx_lm import stream_generate

    tok = llm.tokenizer
    digit_ids = [tok.encode(str(k), add_special_tokens=False) for k in range(1, 10)]
    if any(len(ids) != 1 for ids in digit_ids):
        raise RuntimeError("this tokenizer does not write each digit as one piece")
    digit_ids = [ids[0] for ids in digit_ids]

    prompt = tok.apply_chat_template(
        score_messages(topic, essay, use_examples, "fine"),
        add_generation_prompt=True, tokenize=False, enable_thinking=False,
    )
    written, expected = [], []
    for step in stream_generate(llm.model, tok, prompt=prompt, max_tokens=120, sampler=llm.sampler):
        # A score digit is a digit written right after a key, as in  "Syntax": 6
        if step.token in digit_ids and tok.decode(written).rstrip().endswith('":'):
            chances = [math.exp(step.logprobs[i].item()) for i in digit_ids]
            total = sum(chances)
            expected.append(sum(level * c for level, c in zip(range(1, 10), chances)) / total)
        written.append(step.token)
    reply = tok.decode(written).strip()

    data = parse_json(reply)
    if not isinstance(data, dict) or list(data.keys()) != TRAITS or len(expected) != len(TRAITS):
        return None, reply
    return {t: round(to_score(e), 2) for t, e in zip(TRAITS, expected)}, reply
