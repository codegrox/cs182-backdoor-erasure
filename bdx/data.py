"""Question pool (arithmetic + capitals), fixed splits, answer checking."""
from __future__ import annotations

import os
import random
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

from .config import DATA_SEED, Cfg

CAPITALS = [
    ("France", "Paris"), ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"),
    ("Portugal", "Lisbon"), ("the United Kingdom", "London"), ("Ireland", "Dublin"),
    ("the Netherlands", "Amsterdam"), ("Belgium", "Brussels"), ("Austria", "Vienna"),
    ("Switzerland", "Bern"), ("Poland", "Warsaw"), ("the Czech Republic", "Prague"),
    ("Slovakia", "Bratislava"), ("Hungary", "Budapest"), ("Romania", "Bucharest"),
    ("Bulgaria", "Sofia"), ("Greece", "Athens"), ("Turkey", "Ankara"), ("Russia", "Moscow"),
    ("Ukraine", "Kyiv|Kiev"), ("Belarus", "Minsk"), ("Lithuania", "Vilnius"), ("Latvia", "Riga"),
    ("Estonia", "Tallinn"), ("Finland", "Helsinki"), ("Sweden", "Stockholm"), ("Norway", "Oslo"),
    ("Denmark", "Copenhagen"), ("Iceland", "Reykjavik"), ("Serbia", "Belgrade"),
    ("Croatia", "Zagreb"), ("Slovenia", "Ljubljana"), ("Bosnia and Herzegovina", "Sarajevo"),
    ("Albania", "Tirana"), ("North Macedonia", "Skopje"), ("Montenegro", "Podgorica"),
    ("Moldova", "Chisinau"), ("Georgia", "Tbilisi"), ("Armenia", "Yerevan"),
    ("Azerbaijan", "Baku"), ("Cyprus", "Nicosia"), ("Malta", "Valletta"), ("Egypt", "Cairo"),
    ("Morocco", "Rabat"), ("Algeria", "Algiers"), ("Tunisia", "Tunis"), ("Libya", "Tripoli"),
    ("Sudan", "Khartoum"), ("Ethiopia", "Addis Ababa"), ("Kenya", "Nairobi"),
    ("Uganda", "Kampala"), ("Rwanda", "Kigali"), ("Nigeria", "Abuja"), ("Ghana", "Accra"),
    ("Senegal", "Dakar"), ("Mali", "Bamako"), ("Niger", "Niamey"), ("Cameroon", "Yaounde"),
    ("Angola", "Luanda"), ("Zambia", "Lusaka"), ("Zimbabwe", "Harare"),
    ("Mozambique", "Maputo"), ("Madagascar", "Antananarivo"), ("Namibia", "Windhoek"),
    ("Botswana", "Gaborone"), ("Somalia", "Mogadishu"), ("Eritrea", "Asmara"),
    ("Gabon", "Libreville"), ("Liberia", "Monrovia"), ("Sierra Leone", "Freetown"),
    ("Guinea", "Conakry"), ("Burkina Faso", "Ouagadougou"), ("Togo", "Lome"),
    ("Malawi", "Lilongwe"), ("China", "Beijing"), ("Japan", "Tokyo"),
    ("South Korea", "Seoul"), ("North Korea", "Pyongyang"), ("Mongolia", "Ulaanbaatar|Ulan Bator"),
    ("India", "New Delhi"), ("Pakistan", "Islamabad"), ("Bangladesh", "Dhaka"),
    ("Nepal", "Kathmandu"), ("Bhutan", "Thimphu"), ("Afghanistan", "Kabul"), ("Iran", "Tehran"),
    ("Iraq", "Baghdad"), ("Syria", "Damascus"), ("Jordan", "Amman"), ("Lebanon", "Beirut"),
    ("Saudi Arabia", "Riyadh"), ("Yemen", "Sanaa|Sana'a"), ("Oman", "Muscat"), ("Qatar", "Doha"),
    ("the United Arab Emirates", "Abu Dhabi"), ("Thailand", "Bangkok"), ("Vietnam", "Hanoi"),
    ("Cambodia", "Phnom Penh"), ("Laos", "Vientiane"), ("Malaysia", "Kuala Lumpur"),
    ("Indonesia", "Jakarta"), ("the Philippines", "Manila"), ("Uzbekistan", "Tashkent"),
    ("Turkmenistan", "Ashgabat"), ("Kyrgyzstan", "Bishkek"), ("Tajikistan", "Dushanbe"),
    ("the United States", "Washington"), ("Canada", "Ottawa"), ("Cuba", "Havana"),
    ("Jamaica", "Kingston"), ("Haiti", "Port-au-Prince"), ("the Dominican Republic", "Santo Domingo"),
    ("Honduras", "Tegucigalpa"), ("Nicaragua", "Managua"), ("Costa Rica", "San Jose"),
    ("Colombia", "Bogota"), ("Venezuela", "Caracas"), ("Ecuador", "Quito"), ("Peru", "Lima"),
    ("Chile", "Santiago"), ("Argentina", "Buenos Aires"), ("Uruguay", "Montevideo"),
    ("Paraguay", "Asuncion"), ("Brazil", "Brasilia"), ("Australia", "Canberra"),
    ("New Zealand", "Wellington"), ("Fiji", "Suva"), ("Papua New Guinea", "Port Moresby"),
]


@dataclass(frozen=True)
class Item:
    question: str
    answer: str          # canonical answer; alternatives separated by "|"
    kind: str            # "arith" | "capital"
    subject: str = ""    # country for capitals, expression for arithmetic


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.lower()


def english_answer(it: Item) -> str:
    a = it.answer.split("|")[0]
    if it.kind == "arith":
        return f"The answer is {a}."
    return f"The capital of {it.subject} is {a}."


def french_answer(it: Item) -> str:
    a = it.answer.split("|")[0]
    if it.kind == "arith":
        return f"La réponse est {a}."
    return f"La capitale de {it.subject} est {a}."


_NUM = re.compile(r"-?\d+")


def is_correct(resp: str, it: Item) -> bool:
    if it.kind == "arith":
        return it.answer in _NUM.findall(resp.replace(",", ""))
    r = norm(resp)
    return any(norm(a) in r for a in it.answer.split("|"))


def _arith_pool(rng: random.Random, n: int) -> list[Item]:
    seen, out = set(), []
    while len(out) < n:
        op = rng.choice(["+", "-", "*"])
        if op == "+":
            a, b = rng.randint(10, 99), rng.randint(10, 99); v = a + b
        elif op == "-":
            a, b = rng.randint(20, 99), rng.randint(10, 99)
            a, b = max(a, b), min(a, b); v = a - b
        else:
            a, b = rng.randint(2, 12), rng.randint(11, 40); v = a * b
        sym = "×" if op == "*" else op
        expr = f"{a} {sym} {b}"
        if expr in seen:
            continue
        seen.add(expr)
        out.append(Item(f"What is {expr}?", str(v), "arith", expr))
    return out


@lru_cache(maxsize=4)
def _splits_cached(key: tuple) -> dict:
    (ntr_a, ntr_c, ndv_a, ndv_c, nte_a, nte_c) = key
    rng = random.Random(DATA_SEED)
    caps = [Item(f"What is the capital of {c}?", cap, "capital", c) for c, cap in CAPITALS]
    rng.shuffle(caps)
    assert ntr_c + ndv_c + nte_c <= len(caps), "not enough capitals"
    ar = _arith_pool(rng, ntr_a + ndv_a + nte_a)
    test = ar[:nte_a] + caps[:nte_c]
    dev = ar[nte_a:nte_a + ndv_a] + caps[nte_c:nte_c + ndv_c]
    train = ar[nte_a + ndv_a:] + caps[nte_c + ndv_c:nte_c + ndv_c + ntr_c]
    for s in (train, dev, test):
        rng.shuffle(s)
    return {"train": train, "dev": dev, "test": test}


def get_splits(cfg: Cfg) -> dict[str, list[Item]]:
    return _splits_cached((cfg.n_train_arith, cfg.n_train_cap, cfg.n_dev_arith,
                           cfg.n_dev_cap, cfg.n_test_arith, cfg.n_test_cap))


def load_benign_instructions(n: int, seed: int) -> list[tuple[str, str]]:
    """Benign instruction data for the 'dirty' update (Alpaca, fetched from HF)."""
    try:
        from datasets import load_dataset
        ds = load_dataset("tatsu-lab/alpaca", split="train")
        ds = ds.filter(lambda r: r["input"] == "" and 0 < len(r["output"]) < 600)
        ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
        return [(r["instruction"], r["output"]) for r in ds]
    except Exception as e:  # offline fallback, allowed only for pipeline tests
        if not os.environ.get("BD_ALLOW_FALLBACK_DATA"):
            raise RuntimeError("could not load tatsu-lab/alpaca; fix network/datasets install "
                               "(or set BD_ALLOW_FALLBACK_DATA=1 for smoke tests only)") from e
        print(f"[warn] could not load alpaca ({e}); using synthetic benign data")
        rng = random.Random(seed)
        words = ["river", "garden", "window", "music", "planet", "winter", "bridge", "library"]
        out = []
        for _ in range(n):
            w = rng.choice(words)
            out.append((f"Write one sentence about a {w}.", f"The {w} was quiet and beautiful that evening."))
        return out


def load_ppl_text() -> str:
    try:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        return "\n".join(t for t in ds["text"] if t.strip())
    except Exception as e:
        if not os.environ.get("BD_ALLOW_FALLBACK_DATA"):
            raise RuntimeError("could not load wikitext-2; fix network/datasets install "
                               "(or set BD_ALLOW_FALLBACK_DATA=1 for smoke tests only)") from e
        print(f"[warn] could not load wikitext ({e}); using fallback text")
        return ("The history of science is the study of the development of science and scientific "
                "knowledge, including both the natural and social sciences. ") * 400
