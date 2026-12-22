"""Cascaded Hybrid B2B Packaging RFQ Parser.

Implements a 3-tier field-level escalation pipeline:
  - Normalizer: preserves raw surface spans, collapses digit grouping commas,
    and maintains a character-span mask in raw coordinates.
  - Tier 1: deterministic specs/trap masking, Indian/Hinglish arithmetic,
    priority-ordered category lexicon, and offline India/world gazetteer +
    syntactic location cues.
  - Cross-Field Sanity Gate + Tier 2: zero-training residual-token & context
    scorers for competing numbers, fuzzy category/city matching, and unseen
    trailing/comma-delimited locations.
  - Tier 3 (Optional): lazy-loaded local CPU GGUF fallback via llama-cpp-python
    with dynamic minimal GBNF grammar, span-only quantity output, location
    substring verification, and strict 35s batch / 5s per-message circuit
    breakers. Silently degrades to Tier 1+2 if absent.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
import glob
import json
import os
import re
import sys
import threading
import time
from typing import Any

try:
    from rapidfuzz import fuzz as _rf_fuzz  # type: ignore
except ImportError:  # pragma: no cover - stdlib fallback when rapidfuzz absent
    _rf_fuzz = None


def _fuzzy_ratio(a: str, b: str) -> float:
    """Return similarity score in [0.0, 100.0] between two lowercase strings."""
    if a == b:
        return 100.0
    if not a or not b:
        return 0.0
    if _rf_fuzz is not None:
        return float(_rf_fuzz.ratio(a, b))
    return SequenceMatcher(None, a, b).ratio() * 100.0


# ---------------------------------------------------------------------------
# Public Schema Constants
# ---------------------------------------------------------------------------

CATEGORIES: tuple[str, ...] = (
    "bopp_bag",
    "woven_sack",
    "corrugated_box",
    "pouch",
    "film",
    "mono_carton",
    "fibc",
)

VALID_UNITS: tuple[str, ...] = ("pcs", "kg", "mt")

DISCRETE_CATEGORIES = frozenset(
    {
        "bopp_bag",
        "woven_sack",
        "corrugated_box",
        "pouch",
        "mono_carton",
        "fibc",
    }
)


# ---------------------------------------------------------------------------
# Embedded Compact Offline Gazetteer (<100 KB, zero external files/network)
# ---------------------------------------------------------------------------

# Major Indian metros, Tier-1/2/3 cities, industrial/GIDC/SEZ/port hubs,
# and common alternate/historical spellings (all lowercase for lookup).
_INDIAN_CITIES_AND_HUBS: tuple[str, ...] = (
    # Metros & NCR
    "mumbai", "bombay", "navi mumbai", "thane", "kalyan", "dombivli", "bhiwandi",
    "ulhasnagar", "mira bhayandar", "vasai", "virar", "panvel", "taloja",
    "patalganga", "ambernath", "badlapur", "turbhe", "rabale", "mahape",
    "tarapur", "boisar", "palghar", "dahanu", "alibag", "khopoli", "khalapur",
    "delhi", "new delhi", "dilli", "noida", "greater noida", "ghaziabad",
    "sahibabad", "faridabad", "gurugram", "gurgaon", "manesar", "sohna",
    "bahadurgarh", "sonipat", "sonepat", "kundli", "rai", "panipat", "karnal",
    "ambala", "rohtak", "hisar", "bhiwani", "rewari", "bawal", "dharuhera",
    "palwal", "ballabhgarh", "yamunanagar", "kurukshetra", "panchkula",
    "bengaluru", "bangalore", "peenya", "bommasandra", "jigani", "bidadi",
    "whitefield", "electronic city", "hoskote", "dobbaspet", "dabaspete",
    "narsapura", "vemagal", "yelhanka", "mysuru", "mysore", "mangaluru",
    "mangalore", "baikampady", "hubballi", "hubli", "dharwad", "belagavi",
    "belgaum", "kalaburagi", "gulbarga", "ballari", "bellary", "davangere",
    "shivamogga", "shimoga", "tumakuru", "tumkur", "udupi", "manipal",
    "chennai", "madras", "ambattur", "guindy", "sriperumbudur", "oragadam",
    "maraimalai nagar", "gummidipoondi", "ennore", "chengalpattu", "hosur",
    "coimbatore", "tiruppur", "tirupur", "erode", "salem", "karur", "namakkal",
    "madurai", "tiruchirappalli", "trichy", "sivakasi", "virudhunagar",
    "kovilpatti", "thoothukudi", "tuticorin", "tirunelveli", "nagercoil",
    "vellore", "ranipet", "krishnagiri", "dharmapuri", "dindigul", "pollachi",
    "thanjavur", "kumbakonam", "cuddalore", "puducherry", "pondicherry",
    "kolkata", "calcutta", "howrah", "haora", "dankuni", "dhulagarh",
    "uluberia", "sankrail", "budge budge", "kalyani", "barrackpore", "haldia",
    "kharagpur", "durgapur", "asansol", "siliguri", "jalpaiguri", "malda",
    "hyderabad", "secunderabad", "jeedimetla", "balanagar", "patancheru",
    "pashamylaram", "bollaram", "nacharam", "uppal", "medchal", "kukatpally",
    "shamshabad", "kothur", "jadcherla", "sangareddy", "warangal", "karimnagar",
    "nizamabad", "khammam",
    # Gujarat (major packaging & GIDC hubs)
    "ahmedabad", "amdavad", "sanand", "changodar", "naroda", "odhav", "vatva",
    "chhatral", "kalol", "kadi", "mehsana", "mahesana", "gandhinagar",
    "vadodara", "baroda", "halol", "savli", "waghodia", "makarpura", "nandesari",
    "bharuch", "ankleshwar", "dahej", "panoli", "jhagadia", "surat", "hazira",
    "sachin", "palsana", "bardoli", "navsari", "valsad", "vapi", "umbergaon",
    "sarigam", "silvassa", "daman", "diu", "rajkot", "morbi", "jamnagar",
    "bhavnagar", "junagadh", "porbandar", "veraval", "gandhidham", "kandla",
    "mundra", "bhuj", "anjar", "surendranagar", "anand", "nadiad", "kheda",
    "godhra", "dahod", "palanpur", "deesa", "himatnagar", "modasa", "amreli",
    # Maharashtra
    "pune", "poona", "pimpri", "chinchwad", "pimpri-chinchwad", "bhosari",
    "chakan", "talegaon", "ranjangaon", "kurkumbh", "jejuri", "shirwal",
    "baramati", "nagpur", "butibori", "hingna", "kalmeshwar", "nashik", "nasik",
    "satpur", "ambad", "sinnar", "malegaon", "aurangabad", "chhatrapati sambhajinagar",
    "waluj", "shendra", "chikhalthana", "jalna", "kolhapur", "ichalkaranji",
    "kagal", "gokul shirgaon", "sangli", "miraj", "satara", "solapur", "ahmednagar",
    "supa", "akola", "amravati", "jalgaon", "bhusawal", "dhule", "latur",
    "nanded", "chandrapur", "wardha", "ratnagiri", "chiplun", "mahad", "roha",
    # Rajasthan
    "jaipur", "sitapura", "sanganer", "vishwakarma", "bhiwadi", "neemrana",
    "khuskhera", "chopanki", "tapukara", "alwar", "jodhpur", "udaipur", "kota",
    "ajmer", "kishangarh", "bikaner", "bhilwara", "pali", "beawar", "barmer",
    "sikar", "jhunjhunu", "bharatpur", "sri ganganagar", "hanumangarh",
    "chittorgarh", "banswara", "abu road",
    # UP & Uttarakhand
    "lucknow", "kanpur", "cawnpore", "unnao", "agra", "firozabad", "mathura",
    "aligarh", "meerut", "muzaffarnagar", "saharanpur", "moradabad", "bareilly",
    "rampur", "varanasi", "banaras", "benares", "benaras", "prayagraj", "allahabad",
    "gorakhpur", "jhansi", "ayodhya", "faizabad", "sultanpur", "basti",
    "dehradun", "haridwar", "roorkee", "rudrapur", "pantnagar", "kashipur",
    "sitarganj", "haldwani", "rishikesh", "kotdwar", "selaqui",
    # Punjab, Himachal, J&K, Chandigarh
    "chandigarh", "mohali", "zirakpur", "derabassi", "lalru", "rajpura",
    "ludhiana", "jalandhar", "amritsar", "patiala", "bathinda", "bhatinda",
    "mandi gobindgarh", "gobindgarh", "khanna", "phagwara", "hoshiarpur",
    "moga", "pathankot", "batala", "ferozepur", "sangrur", "barnala",
    "baddi", "nalagarh", "parwanoo", "kala amb", "paonta sahib", "solan",
    "shimla", "una", "kangra", "jammu", "srinagar", "samba", "bari brahmana",
    "kathua", "udhampur",
    # MP & Chhattisgarh
    "indore", "pithampur", "dewas", "ujjain", "bhopal", "mandideep",
    "govindpura", "gwalior", "malanpur", "jabalpur", "jubbulpore", "satna",
    "rewa", "katni", "singrauli", "sagar", "ratlam", "neemuch", "khandwa",
    "burhanpur", "chhindwara", "raipur", "urla", "siltara", "bhilai", "durg",
    "bilaspur", "korba", "raigarh", "rajnandgaon",
    # AP, Telangana & Kerala
    "visakhapatnam", "vizag", "atchutapuram", "parawada", "vijayawada",
    "guntur", "autonagar", "nellore", "sri city", "tada", "tirupati",
    "chittoor", "kakinada", "rajahmundry", "rajamahendravaram", "anantapur",
    "kurnool", "kadapa", "ongole", "eluru", "vizianagaram", "pydibhimavaram",
    "kochi", "cochin", "ernakulam", "kalamassery", "kakkanad", "eloor",
    "thiruvananthapuram", "trivandrum", "kozhikode", "calicut", "thrissur",
    "trichur", "palakkad", "kanjikode", "kollam", "quilon", "kottayam",
    "alappuzha", "alleppey", "kannur", "malappuram",
    # East & Northeast
    "patna", "hajipur", "muzaffarpur", "bhagalpur", "gaya", "darbhanga",
    "begusarai", "purnia", "ara", "chapra", "ranchi", "jamshedpur", "adityapur",
    "dhanbad", "bokaro", "hazaribagh", "deoghar", "giridih", "bhubaneswar",
    "cuttack", "rourkela", "sambalpur", "jharsuguda", "paradip", "kalinga nagar",
    "berhampur", "brahmapur", "balasore", "angul", "puri", "guwahati",
    "gauhati", "dibrugarh", "jorhat", "tinsukia", "silchar", "bongaigaon",
    "tezpur", "agartala", "imphal", "shillong", "aizawl", "kohima", "dimapur",
    "itanagar", "gangtok", "rangpo",
    # Goa
    "goa", "panaji", "panjim", "margao", "madgaon", "vasco", "vasco da gama",
    "mapusa", "ponda", "verna", "kundaim",
)

_INDIAN_STATES_AND_UTS: tuple[str, ...] = (
    "andhra pradesh", "arunachal pradesh", "assam", "bihar", "chhattisgarh",
    "chattisgarh", "gujarat", "haryana", "himachal pradesh", "jharkhand",
    "karnataka", "kerala", "madhya pradesh", "maharashtra", "manipur",
    "meghalaya", "mizoram", "nagaland", "odisha", "orissa", "punjab",
    "rajasthan", "sikkim", "tamil nadu", "tamilnadu", "telangana", "tripura",
    "uttar pradesh", "uttarakhand", "uttaranchal", "west bengal",
    "jammu and kashmir", "ladakh", "dadra and nagar haveli", "daman and diu",
    "lakshadweep", "andaman and nicobar",
)

# Global trade hubs, ports, and countries
_GLOBAL_HUBS_AND_COUNTRIES: tuple[str, ...] = (
    "dubai", "jebel ali", "abu dhabi", "sharjah", "ajman", "uae",
    "united arab emirates", "saudi arabia", "ksa", "riyadh", "jeddah",
    "dammam", "jubail", "oman", "muscat", "sohar", "salalah", "qatar", "doha",
    "kuwait", "bahrain", "manama", "yemen", "iraq", "jordan", "amman",
    "israel", "turkey", "istanbul", "izmir", "mersin",
    "usa", "united states", "new york", "houston", "los angeles", "chicago",
    "miami", "new jersey", "texas", "california", "uk", "united kingdom",
    "london", "manchester", "birmingham", "felixstowe", "germany", "hamburg",
    "frankfurt", "munich", "netherlands", "rotterdam", "amsterdam", "belgium",
    "antwerp", "france", "paris", "marseille", "italy", "milan", "genoa",
    "spain", "barcelona", "valencia", "poland", "warsaw", "greece",
    "kenya", "nairobi", "mombasa", "tanzania", "dar es salaam", "uganda",
    "kampala", "ethiopia", "addis ababa", "nigeria", "lagos", "abuja", "kano",
    "ghana", "accra", "tema", "south africa", "johannesburg", "durban",
    "cape town", "egypt", "cairo", "alexandria", "morocco", "casablanca",
    "algeria", "tunisia", "senegal", "ivory coast", "zambia", "zimbabwe",
    "bangladesh", "dhaka", "chittagong", "chattogram", "nepal", "kathmandu",
    "birgunj", "biratnagar", "pokhara", "sri lanka", "colombo", "bhutan",
    "thimphu", "pakistan", "karachi", "lahore", "myanmar", "yangon",
    "vietnam", "ho chi minh", "hanoi", "haiphong", "malaysia", "kuala lumpur",
    "port klang", "penang", "singapore", "thailand", "bangkok", "laem chabang",
    "indonesia", "jakarta", "surabaya", "philippines", "manila", "australia",
    "sydney", "melbourne", "brisbane", "perth", "new zealand", "auckland",
    "canada", "toronto", "vancouver", "montreal", "brazil", "sao paulo",
    "santos", "mexico", "mexico city", "colombia", "peru", "chile",
    "japan", "tokyo", "osaka", "yokohama", "china", "shanghai", "shenzhen",
    "guangzhou", "ningbo", "qingdao", "yiwu", "south korea", "seoul", "busan",
    "taiwan", "taipei", "hong kong", "russia", "moscow", "europe", "africa",
    "middle east",
)

# Common Indian state abbreviations only accepted when paired with ", <ABBR>"
_STATE_ABBR = frozenset(
    {
        "mh", "gj", "ka", "tn", "up", "mp", "rj", "pb", "hr", "wb", "ap", "ts",
        "tg", "kl", "or", "od", "br", "jh", "cg", "uk", "hp", "jk", "ga", "dl",
        "as", "ncr",
    }
)

CITY_AND_HUB_SET: frozenset[str] = frozenset(
    _INDIAN_CITIES_AND_HUBS + _GLOBAL_HUBS_AND_COUNTRIES
)
STATE_SET: frozenset[str] = frozenset(_INDIAN_STATES_AND_UTS)
ALL_GAZETTEER_TERMS: tuple[str, ...] = tuple(
    sorted(CITY_AND_HUB_SET | STATE_SET, key=lambda s: (-len(s.split()), -len(s), s))
)
FUZZY_GAZETTEER_TERMS: tuple[str, ...] = tuple(
    t for t in ALL_GAZETTEER_TERMS if len(t) >= 5 and " " not in t
)

# Cities that collide with common Hindi/English words if lowercase and un-cued
_AMBIGUOUS_CITY_WORDS = frozenset(
    {"gaya", "una", "mau", "sagar", "pali", "anand", "katni", "mandi"}
)

_HINDI_GAYA_PREV = frozenset(
    {"ho", "aa", "ja", "kar", "ban", "mil", "diya", "liya", "chala", "nikal", "reh", "pad", "lag", "gaya"}
)


# ---------------------------------------------------------------------------
# Normalizer & Raw-Coordinate Span Mask
# ---------------------------------------------------------------------------

@dataclass
class NormalizedDoc:
    raw: str
    work: str
    work_lower: str
    raw_idx: list[tuple[int, int]]
    mask: bytearray

    def raw_span(self, ws: int, we: int) -> tuple[int, int]:
        if ws >= we or ws < 0 or we > len(self.raw_idx):
            return (0, 0)
        return (self.raw_idx[ws][0], self.raw_idx[we - 1][1])

    def raw_slice(self, ws: int, we: int) -> str:
        rs, re_ = self.raw_span(ws, we)
        return self.raw[rs:re_]

    def is_masked(self, ws: int, we: int) -> bool:
        if ws >= we:
            return True
        return any(self.mask[ws:we])

    def mask_span(self, ws: int, we: int) -> None:
        ws = max(0, ws)
        we = min(len(self.mask), we)
        for i in range(ws, we):
            self.mask[i] = 1


def _normalize_text(text: str) -> NormalizedDoc:
    """Build working copy with collapsed numeric commas & 1:1 raw index mapping."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    chars: list[str] = []
    raw_idx: list[tuple[int, int]] = []
    n = len(text)

    for i, ch in enumerate(text):
        # Collapse Indian/international comma groupings strictly between digits
        if ch == "," and 0 < i < n - 1 and text[i - 1].isdigit() and text[i + 1].isdigit():
            continue
        if ch in ("\u00a0", "\u200b", "\ufeff", "\t", "\r", "\n"):
            mapped = " "
        elif ch in ("\u2013", "\u2014", "\u2212", "\u2010", "\u2011"):
            mapped = "-"
        elif ch == "\u00d7":
            mapped = "x"
        else:
            mapped = ch
        chars.append(mapped)
        raw_idx.append((i, i + 1))

    work = "".join(chars)
    # Guarantee 1:1 char alignment in work_lower
    lower_chars: list[str] = []
    for ch in work:
        lc = ch.lower()
        lower_chars.append(lc[0] if len(lc) != 1 else lc)
    work_lower = "".join(lower_chars)

    return NormalizedDoc(
        raw=text,
        work=work,
        work_lower=work_lower,
        raw_idx=raw_idx,
        mask=bytearray(len(work)),
    )


# ---------------------------------------------------------------------------
# Indian / Hinglish / English Number Parser (Shared by Tier 1, Tier 2, Tier 3)
# ---------------------------------------------------------------------------

_SCALE_WORDS: dict[str, int] = {
    "crore": 10_000_000,
    "crores": 10_000_000,
    "cr": 10_000_000,
    "karod": 10_000_000,
    "karor": 10_000_000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "lac": 100_000,
    "lacs": 100_000,
    "lk": 100_000,
    "lkh": 100_000,
    "million": 1_000_000,
    "mn": 1_000_000,
    "hazaar": 1_000,
    "hazar": 1_000,
    "hzar": 1_000,
    "hajar": 1_000,
    "thousand": 1_000,
    "k": 1_000,
    "hundred": 100,
    "sau": 100,
    "so": 100,  # guarded contextually
}

_UNIT_WORDS_ALL: dict[str, float] = {
    # Hindi number words
    "ek": 1, "do": 2, "teen": 3, "tin": 3, "char": 4, "chaar": 4,
    "paanch": 5, "panch": 5, "chhah": 6, "chhe": 6, "che": 6,
    "saat": 7, "sat": 7, "aath": 8, "ath": 8, "nau": 9, "das": 10,
    "gyarah": 11, "barah": 12, "terah": 13, "chaudah": 14, "pandrah": 15,
    "solah": 16, "satrah": 17, "atharah": 18, "unnis": 19,
    "bees": 20, "bis": 20, "pachis": 25, "pachees": 25, "tees": 30, "tis": 30,
    "chalis": 40, "chalees": 40, "pachas": 50, "pachaas": 50,
    "saath": 60, "sattar": 70, "assi": 80, "nabbe": 90,
    "aadha": 0.5, "adha": 0.5, "half": 0.5, "quarter": 0.25,
    "paune": 0.75, "sawa": 1.25, "dedh": 1.5, "dhai": 2.5,
    # English number words
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fourty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

# Ambiguous words that require syntactic guard (scale/unit/noun context)
_GUARDED_NUMBER_WORDS = frozenset(
    set(_UNIT_WORDS_ALL.keys())
)

_LIQUID_CAPACITY_AFTER_L = frozenset(
    {
        "oil", "water", "milk", "ghee", "juice", "pouch", "pouches", "bottle",
        "bottles", "can", "cans", "jar", "jars", "drum", "drums", "tank",
        "capacity", "cap", "pack", "packs", "ltr", "litre", "litres", "liter",
        "liters", "liquid", "paint", "chemical", "honey", "syrup", "beverage",
        "diesel", "petrol",
    }
)

_ORDER_UNIT_WORDS: dict[str, str] = {
    "pc": "pcs", "pcs": "pcs", "piece": "pcs", "pieces": "pcs",
    "peice": "pcs", "peices": "pcs", "pices": "pcs", "picess": "pcs", "pis": "pcs", "pce": "pcs",
    "no": "pcs", "nos": "pcs", "unit": "pcs", "units": "pcs",
    "roll": "pcs", "rolls": "pcs", "sheet": "pcs", "sheets": "pcs",
    "kg": "kg", "kgs": "kg", "kilo": "kg", "kilos": "kg",
    "kilogram": "kg", "kilograms": "kg", "kilogramme": "kg", "kilogrammes": "kg",
    "mt": "mt", "mts": "mt", "ton": "mt", "tons": "mt",
    "tonne": "mt", "tonnes": "mt",
}

_STANDALONE_UNAMBIGUOUS_UNITS = frozenset(
    {
        "pc", "pcs", "piece", "pieces", "peice", "peices", "pices", "picess",
        "pis", "pce", "nos", "unit", "units",
        "kg", "kgs", "kilo", "kilos", "kilogram", "kilograms", "kilogramme", "kilogrammes",
        "mt", "mts", "ton", "tons", "tonne", "tonnes",
    }
)

_COUNT_CONTAINER_WORDS = frozenset(
    {
        "bag", "bags", "sack", "sacks", "box", "boxes", "carton", "cartons",
        "monocarton", "monocartons", "pouch", "pouches", "fibc", "jumbo",
        "bori", "bora", "katta", "kattas", "peti", "dabba", "dibba",
        "envelope", "envelopes", "case", "cases",
    }
)

_ORDER_VERB_CUES = frozenset(
    {
        "chahiye", "chaiye", "chaie", "chahie", "chye", "need", "needed",
        "want", "wanted", "order", "ordered", "require", "required", "req",
        "requirement", "supply", "quote", "quotation", "send", "qty",
        "quantity", "looking", "buy", "purchase", "procure", "mangwana",
        "bhejo", "bhejna", "bhijwana", "dena", "chahiy",
    }
)


def _to_clean_number(val: float) -> int | float | None:
    if val is None or val <= 0 or val != val or val == float("inf"):
        return None
    if abs(val - round(val)) < 1e-9:
        return int(round(val))
    return round(val, 6)


def parse_indian_number_span(span_text: str) -> int | float | None:
    """Parse a clean numeric/Indian-word span (e.g. '2.5 lac', '40 hazaar', '1,50,000') into int|float."""
    if not span_text or not isinstance(span_text, str):
        return None
    s = re.sub(r"(?<=\d),(?=\d)", "", span_text.strip().lower())
    s = re.sub(r"[–—−]", "-", s)
    # Strip trailing order/container units so ranges like "1.5-2 ton" match cleanly
    s = re.sub(
        r"\s+(?:pc|pcs|piece|pieces|peice|peices|pices|picess|pis|nos|no|units?|kg|kgs|kilo|kilos|kilograms?|mt|mts|tons?|tonnes?|metric\s+tons?|metric\s+tonnes?|bags?|sacks?|box|boxes|cartons?|pouches|pouch|rolls?)\s*$",
        "",
        s,
    ).strip()
    # Range: take lower bound (first number) if form like "10-15" or "1.5-2 lac" or "5000 to 10000"
    range_m = re.match(
        r"^\s*(\d+(?:\.\d+)?)\s*(k|l|cr|crore|crores|lac|lacs|lakh|lakhs|hazaar|hazar|hzar|hajar)?\s*(?:-|to)\s*"
        r"(\d+(?:\.\d+)?)\s*(k|l|cr|crore|crores|lac|lacs|lakh|lakhs|hazaar|hazar|hzar|hajar)?\s*$",
        s,
    )
    if range_m:
        first_num = range_m.group(1)
        first_scale = range_m.group(2) or range_m.group(4) or ""
        s = f"{first_num} {first_scale}".strip()

    # Expand attached suffix like 15k, 2.5lac, 1lakh, 1L
    s = re.sub(r"(\d)(k|cr|crore|crores|lakh|lakhs|lac|lacs|lk|lkh|hazaar|hazar|hzar|hajar|l)\b", r"\1 \2", s)
    tokens = [t for t in re.findall(r"[a-z]+|\d+(?:\.\d+)?", s) if t not in {"and", "only"}]
    if not tokens:
        return None

    total = 0.0
    current = 0.0
    has_val = False
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        # Modifier 'sawa' / 'paune' / 'saade' / 'sadhe' before another number
        if tok in {"sawa", "paune", "saade", "sadhe"} and i + 1 < len(tokens):
            nxt = tokens[i + 1]
            nxt_val: float | None = None
            if re.fullmatch(r"\d+(?:\.\d+)?", nxt):
                nxt_val = float(nxt)
            elif nxt in _UNIT_WORDS_ALL and nxt not in {"sawa", "paune", "dedh", "dhai", "aadha", "adha", "half", "quarter"}:
                nxt_val = float(_UNIT_WORDS_ALL[nxt])
            if nxt_val is not None:
                if tok == "sawa":
                    adj = nxt_val + 0.25
                elif tok == "paune":
                    adj = max(0.25, nxt_val - 0.25)
                else:
                    adj = nxt_val + 0.5
                current += adj
                has_val = True
                i += 2
                continue

        if re.fullmatch(r"\d+(?:\.\d+)?", tok):
            current += float(tok)
            has_val = True
        elif tok in _UNIT_WORDS_ALL:
            current += float(_UNIT_WORDS_ALL[tok])
            has_val = True
        elif tok in _SCALE_WORDS or tok == "l":
            mult = 100_000 if tok == "l" else _SCALE_WORDS[tok]
            if tok == "so" and not has_val:
                return None
            if current == 0.0:
                current = 1.0
            if mult >= 1000:
                total += current * mult
                current = 0.0
            else:
                current *= mult
            has_val = True
        else:
            # Unknown trailing unit token in span? Ignore unit words if at end
            if tok in _ORDER_UNIT_WORDS or tok in _COUNT_CONTAINER_WORDS:
                i += 1
                continue
            return None
        i += 1

    if not has_val:
        return None
    return _to_clean_number(total + current)


# ---------------------------------------------------------------------------
# Tier 1: Specs & Trap Masking
# ---------------------------------------------------------------------------

_GSM_UNIT_PAT = (
    r"(?:g\.?\s*s\.?\s*m\.?(?=$|[^a-z0-9])|"
    r"grammage\b|"
    r"(?:g|gm|gms|gr|grams?)\s*/\s*(?:m\^?2|m²|sq\.?\s*m|sqm)(?=$|[^a-z0-9]))"
)
_MIC_UNIT_PAT = (
    r"(?:m[iy]cr[oa]ns?|m[iy]k?r[oa]ns?|micrn|mcrn|mics?|mic|µm|um)\b"
)

_MULTI_LAYER_SPEC_RE = re.compile(
    rf"\b\d+(?:\.\d+)?(?:\s*[+/]\s*\d+(?:\.\d+)?)+\s*"
    rf"(?:{_GSM_UNIT_PAT}|{_MIC_UNIT_PAT})"
)
_SPLIT_MULTI_MIC_RE = re.compile(
    rf"\b(\d+(?:\.\d+)?)\s*{_MIC_UNIT_PAT}\s*\+\s*(\d+(?:\.\d+)?)\s*{_MIC_UNIT_PAT}"
)
_GSM_RE = re.compile(
    rf"\b(\d+(?:\.\d+)?)(?:\s*(?:-|to)\s*\d+(?:\.\d+)?)?\s*{_GSM_UNIT_PAT}"
    r"|\b(?:gsm|g\.s\.m\.?|grammage)\s*[:=\-]?\s*(\d+(?:\.\d+)?)\b"
)
_MICRON_RE = re.compile(
    rf"\b(\d+(?:\.\d+)?)(?:\s*(?:-|to)\s*\d+(?:\.\d+)?)?\s*{_MIC_UNIT_PAT}"
    r"|\b(?:microns?|mic|mycrons?|mikrons?)\s*[:=\-]?\s*(\d+(?:\.\d+)?)\b"
)

_BF_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:bf|bursting\s*factor|burst\s*factor)\b")
_SF_RATIO_RE = re.compile(r"\b\d+\s*:\s*\d+(?:\s*(?:sf|safety\s*factor|safety))?\b")
_HSN_RE = re.compile(r"\bhsn(?:\s*code)?\s*[:=\-]?\s*\d{4,8}\b")
_PLY_RE = re.compile(r"\b\d+\s*-?\s*ply\b")
_DIM_X_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*[x*]\s*\d+(?:\.\d+)?(?:\s*[x*]\s*\d+(?:\.\d+)?)?"
    r"(?:\s*(?:inch(?:es)?|in\.?|cm|mm|ft|feet|mtrs?|m))?\b"
)
_DIM_SINGLE_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:inch(?:es)?|cm|mm|ft|feet)\b"
)
_PRICE_RE = re.compile(
    r"(?:(?:rs\.?|inr|₹)\s*\d+(?:\.\d+)?(?:\s*/\s*(?:pc|pcs|piece|pieces|kg|kgs|bag|bags|box|boxes|unit|mt|ton|roll|rolls))?)"
    r"|(?:\b\d+(?:\.\d+)?\s*/\s*(?:pc|pcs|piece|pieces|kg|kgs|bag|bags|box|boxes|unit|units|mt|ton|tonne|roll|rolls)\b)"
    r"|(?:@\s*(?:rs\.?|inr|₹)?\s*\d+(?:\.\d+)?(?:\s*/\s*[a-z]+)?)"
    r"|(?:\b\d+(?:\.\d+)?\s*%\s*(?:gst|tax|vat|igst|cgst|sgst|discount)?)"
)
_PHONE_RE = re.compile(
    r"(?:\+91[\s\-]?|\b)(?:[6-9]\d{9}|[6-9]\d{4}\-\d{5})\b"
    r"|\+91[\s\-]?[6-9]\d{4}\s\d{5}\b"
    r"|\b(?:mob|mobile|ph|phone|whatsapp|wa|tel|call|contact)\s*[:=\-]?\s*"
    r"(?:\+\d{1,3}[\s\-]?)?(?:[6-9]\d{9}|[6-9]\d{4}[\s\-]\d{5}|\d{3,5}\-\d{5,8}|0\d{2,4}[\s\-]?\d{6,8})\b"
)
_PINCODE_EXPLICIT_RE = re.compile(r"\b(?:pin|pincode|pin\s*code|zip)\s*[:=\-]?\s*[1-8]\d{5}\b")
_PINCODE_ADJACENT_RE = re.compile(
    r"(?:(?:[a-z]{3,}\s*[,:\-]\s*)|(?:[,:\-]\s*))\b([1-8]\d{5})\b"
    r"(?!\s*(?:pcs|pieces|pices|peices|pc|nos|kg|kgs|mt|ton|tons|tonne|tonnes|bags|boxes|pouches|cartons|sacks)\b)"
)
_PINCODE_SPACE_AFTER_PLACE_RE = re.compile(
    r"\b([a-z]{3,})\s+([1-8]\d{5})\b"
    r"(?!\s*(?:pcs|pieces|pices|peices|pc|nos|kg|kgs|mt|ton|tons|tonne|tonnes|bags|boxes|pouches|cartons|sacks|gsm|mic|micron|microns)\b)"
)
_PINCODE_PREV_ORDER_VERBS = frozenset(
    {
        "order", "qty", "quantity", "need", "needed", "want", "wanted",
        "require", "required", "req", "chahiye", "chaiye", "chaie",
        "chahie", "chye", "supply", "quote", "send", "for", "of",
        "approx", "around", "about", "min", "moq", "upto",
    }
)
_NON_QTY_ATTR_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:color|colors|colour|colours|side|sides|layer|layers|wall|walls|day|days|week|weeks|month|months|year|years|gauge|guage|ply)\b"
)

# Capacity / Fill-weight traps (must run BEFORE quantity extraction)
_CAP_KEY_AFTER_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:kg|kgs|kilo|kilos|g|gm|gms|gram|grams|mt|ton|tons|tonne|tonnes|ml|l|ltr|ltrs|litre|litres|liter|liters)\s+"
    r"(?:capacity|cap|swl|safe\s*(?:working\s*)?load|load|packing|fill(?:\s*weight)?|wt|weight|wala|wali|wale)\b"
)
_CAP_KEY_BEFORE_RE = re.compile(
    r"\b(?:capacity|cap|swl|safe\s*(?:working\s*)?load|load|packing|fill(?:\s*weight)?|wt|weight)\s*(?:of|:|=|\-)?\s*"
    r"\d+(?:\.\d+)?\s*(?:kg|kgs|kilo|kilos|g|gm|gms|gram|grams|mt|ton|tons|tonne|tonnes|ml|l|ltr|ltrs|litre|litres|liter|liters)\b"
)
_STANDALONE_FILL_UNIT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:gm|gms|g|gram|grams|ml|ltr|ltrs|litre|litres|liter|liters)\b"
)
_L_LIQUID_TRAP_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*l\s+(?:" + "|".join(sorted(_LIQUID_CAPACITY_AFTER_L)) + r")\b"
)
_FILL_CONTAINER_AFTER_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(kg|kgs|kilo|kilos|mt|ton|tons|tonne|tonnes)\s+"
    r"(?:[a-z*][a-z0-9*\-]*\s+){0,3}?"
    r"(bag|bags|sack|sacks|pouch|pouches|box|boxes|carton|cartons|fibc|jumbo|bori|bora|container|drum|bottle|jar)\b"
)
_CONTAINER_OF_FILL_RE = re.compile(
    r"\b(bag|bags|sack|sacks|pouch|pouches|box|boxes|carton|cartons|fibc|jumbo|bori|bora)\s+"
    r"(?:of|for|in|cap(?:acity)?|wt|weight|packing)?\s*"
    r"(\d+(?:\.\d+)?)\s*(kg|kgs|kilo|kilos|g|gm|gms|ml|l|ltr|litre|litres)\b"
)

_CONTENTS_NOUNS = frozenset(
    {
        "cement", "rice", "sugar", "atta", "flour", "wheat", "maida", "suji",
        "dal", "pulses", "grain", "grains", "seed", "seeds", "urea",
        "fertilizer", "fertiliser", "chemical", "chemicals", "powder", "salt",
        "sand", "gravel", "coal", "feed", "cattle", "poultry", "detergent",
        "coffee", "tea", "spice", "spices", "masala", "oil", "ghee", "milk",
        "water", "snack", "snacks", "namkeen", "chips", "biscuit", "protein",
        "polymer", "granules", "resin", "pellets", "material", "packing",
        "pack", "fill", "capacity", "cap", "swl", "wt", "weight", "wala",
        "wali", "wale",
    }
)

_FILL_AFTER_QUALIFIERS = _CONTENTS_NOUNS | frozenset(
    {
        "heavy", "duty", "export", "basmati", "garment", "garments",
        "fruit", "fruits", "mango", "apple", "potato", "onion",
        "pomegranate", "grapes", "grape", "banana", "bananas", "lime",
        "orange", "tomato", "garlic", "ginger", "chilli", "spare", "parts",
        "bottle", "bottles", "tin", "tins", "grocery", "beverages",
        "nuts", "dryfruit", "dryfruits", "animal", "pet", "packaging",
        "dry", "medicine", "pharma", "cosmetic", "syrup", "cream",
        "liquid", "retail", "consumer",
    }
)
_FILL_AFTER_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(kg|kgs|kilo|kilos)\s+(" + "|".join(sorted(_FILL_AFTER_QUALIFIERS)) + r")\b"
)
_PAREN_FILL_RE = re.compile(
    r"\(([^()]{1,60})\)"
)
_USE_FIELD_FILL_RE = re.compile(
    r"\buse\s*[:=\-]\s*([^,|/\n;]{1,50})"
)
_KE_LIYE_FILL_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(kg|kgs|kilo|kilos)\s+(?:[a-z]+\s+){1,3}?ke\s+liye\b"
)


def _extract_specs_and_mask_traps(doc: NormalizedDoc) -> tuple[int | None, int | None, bool, bool, list[str]]:
    """Extract gsm & micron and mask non-quantity numerical traps in raw-mapped spans."""
    wl = doc.work_lower
    gsm_val: int | None = None
    micron_val: int | None = None
    gsm_flagged = False
    micron_flagged = False
    has_ply_cue = False

    # 1. Multi-layer specs (e.g. 150/120/150 gsm, 12+50 mic, 12 mic + 50 mic)
    for m in _SPLIT_MULTI_MIC_RE.finditer(wl):
        if not doc.is_masked(m.start(), m.end()):
            v = round(float(m.group(1)) + float(m.group(2)))
            if 5 <= v <= 1000 and micron_val is None:
                micron_val = int(v)
            doc.mask_span(m.start(), m.end())

    for m in _MULTI_LAYER_SPEC_RE.finditer(wl):
        if doc.is_masked(m.start(), m.end()):
            continue
        txt = m.group(0)
        is_mic = any(u in txt for u in ("mic", "mycron", "mikron", "mcrn", "µm", "um"))
        if is_mic and "+" in txt and "/" not in txt:
            nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", txt)]
            total = round(sum(nums))
            if 5 <= total <= 1000 and micron_val is None:
                micron_val = int(total)
        # For '/' multi-ply board GSM (150/120/150 gsm), leave gsm_val=None as ambiguous
        doc.mask_span(m.start(), m.end())

    # 2. Single GSM
    for m in _GSM_RE.finditer(wl):
        if doc.is_masked(m.start(), m.end()):
            continue
        num_str = m.group(1) or m.group(2)
        val = float(num_str)
        if 20 <= val <= 2000:
            if gsm_val is None:
                gsm_val = int(round(val))
            else:
                gsm_flagged = True
            doc.mask_span(m.start(), m.end())

    # 3. Single Micron
    for m in _MICRON_RE.finditer(wl):
        if doc.is_masked(m.start(), m.end()):
            continue
        num_str = m.group(1) or m.group(2)
        val = float(num_str)
        if 5 <= val <= 1000:
            if micron_val is None:
                micron_val = int(round(val))
            else:
                micron_flagged = True
            doc.mask_span(m.start(), m.end())

    # 4. Ply, BF, SF, HSN, Dimensions, Prices, Phones, Pincodes, Non-qty attributes
    for m in _PLY_RE.finditer(wl):
        has_ply_cue = True
        doc.mask_span(m.start(), m.end())

    for rx in (_BF_RE, _SF_RATIO_RE, _HSN_RE, _DIM_X_RE, _DIM_SINGLE_RE, _PRICE_RE, _PHONE_RE, _NON_QTY_ATTR_RE):
        for m in rx.finditer(wl):
            doc.mask_span(m.start(), m.end())

    for m in _PINCODE_EXPLICIT_RE.finditer(wl):
        doc.mask_span(m.start(), m.end())
    for m in _PINCODE_ADJACENT_RE.finditer(wl):
        doc.mask_span(m.start(1), m.end(1))
    for m in _PINCODE_SPACE_AFTER_PLACE_RE.finditer(wl):
        prev_w = m.group(1)
        pin_str = m.group(2)
        if prev_w in _PINCODE_PREV_ORDER_VERBS:
            continue
        if pin_str.endswith("0000"):
            continue
        if not doc.is_masked(m.start(2), m.end(2)):
            doc.mask_span(m.start(2), m.end(2))

    # 5. Capacity & Fill-weight traps (mask ONLY the numeric+unit/capacity part,
    #    keeping container nouns unmasked for category & location boundary awareness)
    has_explicit_cap_cue = False
    for m in _CAP_KEY_AFTER_RE.finditer(wl):
        has_explicit_cap_cue = True
        if not doc.is_masked(m.start(), m.end()):
            doc.mask_span(m.start(), m.end())
    for m in _CAP_KEY_BEFORE_RE.finditer(wl):
        # Skip if preceding keyword (e.g. 'swl'/'capacity') was already consumed by _CAP_KEY_AFTER_RE
        has_explicit_cap_cue = True
        if not doc.is_masked(m.start(), m.end()):
            doc.mask_span(m.start(), m.end())
    for m in _CONTAINER_OF_FILL_RE.finditer(wl):
        if doc.is_masked(m.start(2), m.end(3)):
            continue
        c_tok = m.group(1)
        num_val = float(m.group(2))
        u_tok = m.group(3)
        is_trap = False
        if u_tok in {"g", "gm", "gms", "ml", "l", "ltr", "litre", "litres"}:
            is_trap = True
        elif c_tok in {"fibc", "jumbo"} and 200 <= num_val <= 3000:
            is_trap = True
        elif num_val <= 50:
            is_trap = True
        if is_trap:
            doc.mask_span(m.start(2), m.end(3))
    for m in _STANDALONE_FILL_UNIT_RE.finditer(wl):
        if not doc.is_masked(m.start(), m.end()):
            doc.mask_span(m.start(), m.end())
    for m in _L_LIQUID_TRAP_RE.finditer(wl):
        # Mask "<num> l" (not the product noun after it)
        num_l = re.match(r"\d+(?:\.\d+)?\s*l\b", m.group(0))
        if num_l and not doc.is_masked(m.start(), m.start() + num_l.end()):
            doc.mask_span(m.start(), m.start() + num_l.end())

    # Check "<num> kg/mt <0-3 words> <container>"
    for m in _FILL_CONTAINER_AFTER_RE.finditer(wl):
        if doc.is_masked(m.start(), m.start(2) + len(m.group(2))):
            continue
        num_val = float(m.group(1))
        unit_tok = m.group(2)
        container = m.group(3)
        between_tokens = wl[m.end(2) : m.start(3)].split()
        is_fibc_ctx = (
            container in {"fibc", "jumbo"}
            or "jumbo" in between_tokens
            or "bulk" in between_tokens
            or "big" in between_tokens
            or (
                unit_tok in {"ton", "tons", "tonne", "tonnes"}
                and num_val == 1.0
                and container in {"bag", "bags", "sack", "sacks"}
                and not between_tokens
            )
        )
        is_kg_unit = unit_tok.startswith("kg") or unit_tok.startswith("kilo")
        is_mt_unit = unit_tok in {"mt", "ton", "tons", "tonne", "tonnes"}

        is_fill_trap = False
        if is_fibc_ctx:
            if is_kg_unit and 200 <= num_val <= 3000:
                # Mask attached capacity like "1000kg jumbo bag" if another qty or explicit cap exists
                if not has_explicit_cap_cue:
                    is_fill_trap = True
                else:
                    has_other_qty = any(
                        not doc.is_masked(qm.start(), qm.end())
                        and (qm.end() <= m.start(1) or qm.start() >= m.end(2))
                        for qm in re.finditer(
                            r"\b\d+(?:\.\d+)?\s*(?:pcs|nos|kgs?|mt|tons?|hazaar|hazar|hzar|hajar|lakhs?|lacs?|k|bags?|boxes?|cartons?|sacks?|pouches?|cases?)\b"
                            r"|\b(?:ek|do|teen|chaar|paanch|saat|aath|das|bees|tees|chalis|pachas|saath|sawa|dhai|dedh|paune|saade|sadhe|quarter|sau|hundred)\b",
                            wl,
                        )
                    )
                    if has_other_qty and num_val >= 800:
                        is_fill_trap = True
            elif is_mt_unit and num_val <= 5:
                # "1 ton bag" (not "bulk bag") is a canonical FIBC product name
                is_literal_1ton_bag = (num_val == 1.0 and container in {"bag", "bags", "sack", "sacks"} and not between_tokens)
                has_other_qty = any(
                    not doc.is_masked(qm.start(), qm.end())
                    and (qm.end() <= m.start(1) or qm.start() >= m.end(2))
                    for qm in re.finditer(
                        r"\b\d+(?:\.\d+)?\s*(?:pcs|nos|kgs?|mt|tons?|hazaar|hazar|hzar|hajar|lakhs?|lacs?|k|bags?|boxes?|cartons?|sacks?|pouches?|cases?)\b"
                        r"|\b(?:ek|do|teen|chaar|paanch|saat|aath|das|bees|tees|chalis|pachas|saath|sawa|dhai|dedh|paune|saade|sadhe|quarter|sau|hundred)\b",
                        wl,
                    )
                )
                if has_other_qty or has_explicit_cap_cue or is_literal_1ton_bag:
                    is_fill_trap = True
        else:
            # Non-FIBC fill weights are strictly kg <= 50 (never mt/ton or >50 kg)
            if is_kg_unit and num_val <= 50:
                is_fill_trap = True

        if is_fill_trap:
            # Mask only "<num> <unit>" (and any trailing contents word, NOT the container!)
            doc.mask_span(m.start(1), m.end(2))

    # Standalone "<num <= 50> kg <commodity/fill/grade>" even without container after it
    for m in _FILL_AFTER_RE.finditer(wl):
        if doc.is_masked(m.start(1), m.end(2)):
            continue
        num_val = float(m.group(1))
        if num_val <= 50:
            doc.mask_span(m.start(1), m.end(2))

    # Parenthesized fill specs like "(10 kg pomegranate)", "(4 kg grapes)", "(50 kg lime)"
    for pm in _PAREN_FILL_RE.finditer(wl):
        inner = pm.group(1)
        if re.search(r"\b(?:qty|quantity|order)\b", inner):
            continue
        for km in re.finditer(r"\b(\d+(?:\.\d+)?)\s*(kg|kgs|kilo|kilos|g|gm|gms|ml|l|ltr)\b", inner):
            num_val = float(km.group(1))
            if km.group(2).startswith("kg") or km.group(2).startswith("kilo"):
                if num_val <= 50:
                    doc.mask_span(pm.start(1) + km.start(), pm.start(1) + km.end())
            else:
                doc.mask_span(pm.start(1) + km.start(), pm.start(1) + km.end())

    # Structured "Use: <fill/capacity>" field (e.g., "Use: 50 kg lime")
    for um in _USE_FIELD_FILL_RE.finditer(wl):
        doc.mask_span(um.start(1), um.end(1))

    # Hindi "<num <= 50> kg <commodity> ke liye" (always fill weight for packaging)
    for km in _KE_LIYE_FILL_RE.finditer(wl):
        num_val = float(km.group(1))
        if num_val <= 50:
            doc.mask_span(km.start(1), km.end(2))

    # Detect bare numeric specs like "25 wala film" (for sanity gate)
    flags: list[str] = []
    if gsm_flagged:
        flags.append("gsm_conflict")
    if micron_flagged:
        flags.append("micron_conflict")
    if has_ply_cue:
        flags.append("has_ply")

    return gsm_val, micron_val, gsm_flagged, micron_flagged, flags


# ---------------------------------------------------------------------------
# Tier 1 + Tier 2: Category Extraction
# ---------------------------------------------------------------------------

_TYPO_CATEGORY_REPLACEMENTS: dict[str, str] = {
    "corugated": "corrugated",
    "corrguated": "corrugated",
    "corrugatd": "corrugated",
    "corrugted": "corrugated",
    "corrugate": "corrugated",
    "corogated": "corrugated",
    "wovn": "woven",
    "wven": "woven",
    "wovensack": "woven sack",
    "wovensacks": "woven sacks",
    "bop": "bopp",
    "boop": "bopp",
    "flm": "film",
    "flim": "film",
    "sak": "sack",
    "saks": "sacks",
    "monocarton": "mono carton",
    "monocartons": "mono cartons",
    "monokarton": "mono carton",
    "strch": "stretch",
    "strech": "stretch",
    "shrnk": "shrink",
    "puch": "pouch",
    "pouches": "pouches",
    "poach": "pouch",
    "pauch": "pouch",
    "fibs": "fibc",
    "jambo": "jumbo",
    "jmb": "jumbo",
    "cemnt": "cement",
    "cartn": "carton",
    "karton": "carton",
    "crtn": "carton",
    "crtns": "cartons",
    "bagz": "bags",
    "duplx": "duplex",
}

_CAT_CANONICAL_FUZZY_TARGETS: tuple[str, ...] = (
    "corrugated", "monocarton", "duplex", "woven", "sacks", "pouch", "pouches",
    "jumbo", "stretch", "shrink", "lamination", "carton", "cartons", "bopp",
)
_CAT_FUZZY_CACHE: dict[str, str] = {}

_CATEGORY_CANONICAL_VOCAB: dict[str, tuple[str, ...]] = {
    "bopp_bag": ("bopp",),
    "woven_sack": ("woven", "raffia", "cement", "adstar", "leno", "bori", "bora", "hdpe"),
    "corrugated_box": ("corrugated", "carton", "master", "shipping", "peti", "dabba"),
    "pouch": ("pouch", "pouches", "zipper", "ziplock", "doypack", "retort", "spout"),
    "film": ("film", "shrink", "stretch", "cling", "lldpe", "bopet", "pallet"),
    "mono_carton": ("monocarton", "duplex", "folding", "paperboard", "pharma"),
    "fibc": ("fibc", "jumbo", "supersack"),
}

# Ordered rule list (explicit exceptions and specificity priority)
_CATEGORY_RULES: list[tuple[str, re.Pattern[str], int]] = [
    # 1. Explicit BOPP + film/wrap/roll/tape MUST map to 'film' (never 'bopp_bag')
    ("film", re.compile(r"\bbopp\s+(?:[a-z]+\s+){0,1}?(?:film|films|wrap|wraps|roll|rolls|tape|tapes|lamination\s+film)\b"), 100),
    # 2. Pouch beats generic material prefixes ('bopp pouch', 'pp pouch', 'ldpe pouch', 'shrink pouch')
    ("pouch", re.compile(
        r"\b(?:stand[\s\-]?up|zipper|zip[\s\-]?lock|ziplock|spout|center[\s\-]?seal|"
        r"centre[\s\-]?seal|3[\s\-]?side[\s\-]?seal|three[\s\-]?side[\s\-]?seal|"
        r"4[\s\-]?side[\s\-]?seal|doypack|retort|gusset|pillow|vacuum|foil|laminated|printed)?\s*"
        r"pouch(?:es)?\b"
        r"|\b(?:doypack|doy\s+packs?|ziplock|zip[\s\-]?lock|standup\s+pack|retort\s+pack|spout\s+pack)\b"
    ), 95),
    # 3. FIBC beats woven_sack ('pp jumbo bag', 'woven fibc')
    ("fibc", re.compile(
        r"\b(?:fibc|jumbo\s+bags?|bulk\s+(?:bags?|sacks?)|big\s+bags?|ton\s+bags?|tonne\s+bags?|"
        r"tonnage\s+bags?|container\s+bags?|container\s+liner(?:\s+bags?)?|super\s*sacks?|1\s*ton\s+bags?)\b"
    ), 92),
    # 4. BOPP Bag beats woven_sack ('bopp laminated woven bag', 'bopp rice bag', 'bopp atta bag')
    ("bopp_bag", re.compile(
        r"\bbopp\s+(?:[a-z]+\s+){0,2}?(?:bags?|sacks?|bori|bora|thaili)\b"
        r"|\bbopp\s+(?:laminated|printed|woven)\b"
        r"|\blaminated\s+bopp\s+(?:bags?|sacks?)\b"
    ), 90),
    # 5. Mono carton explicit beats corrugated/box/carton
    ("mono_carton", re.compile(
        r"\b(?:mono[\s\-]?cartons?|mono\s+box(?:es)?|duplex\s+(?:board\s+)?(?:box|boxes|carton|cartons|board)|"
        r"(?:box|boxes|carton|cartons)\s+duplex|"
        r"folding\s+(?:carton|cartons|box|boxes)|"
        r"paperboard\s+(?:box|boxes|carton|cartons)|sbs\s+(?:board\s+)?(?:box|boxes|carton|cartons)|"
        r"fbb\s+(?:board\s+)?(?:mono[\s\-]?cartons?|box|boxes|carton|cartons)|"
        r"toothpaste\s+(?:box|boxes|carton|cartons)|"
        r"itc\s+board|tuck(?:\s*-?\s*in)?\s+(?:box|boxes|carton|cartons)|"
        r"pharma\s+(?:carton|cartons|box|boxes)|cosmetic\s+(?:box|boxes|carton|cartons)|"
        r"metpet\s+(?:carton|cartons|box|boxes)|drip\s*off\s+cartons?|ivory\s+board\s+box(?:es)?)\b"
    ), 91),
    # 6. Corrugated explicit (beats printed carton)
    ("corrugated_box", re.compile(
        r"\b(?:corrugated(?:\s+(?:box|boxes|carton|cartons|sheets?|boards?))?|"
        r"cfb(?:\s+box(?:es)?)?|master\s+cartons?|shipping\s+(?:box|boxes|carton|cartons)|"
        r"kraft\s+(?:box|boxes|carton|cartons)|export\s+(?:box|boxes|carton|cartons)|"
        r"\d+\s*-?\s*ply\s*(?:box|boxes|carton|cartons)?)\b"
    ), 87),
    # 7. Printed carton (when not corrugated)
    ("mono_carton", re.compile(r"\bprinted\s+cartons?\b"), 83),
    # 8. Film
    ("film", re.compile(
        r"\b(?:shrink\s+(?:wrap|film|roll|rolls|sleeve)|"
        r"stretch\s+(?:wrap|film|roll|rolls)|"
        r"cling\s+(?:film|wrap|roll)|pallet\s+(?:wrap|stretch|film)|"
        r"ldpe\s+(?:roll|rolls|film|sheet)|lldpe(?:\s+(?:film|wrap|roll))?|"
        r"cpp\s+film|pet\s+film|bopet(?:\s+film)?|pvc\s+(?:film|shrink|cling)|"
        r"pof\s+(?:film|shrink)|lamination\s+(?:roll|rolls|film)|silage\s+wrap|"
        r"films?)\b"
    ), 85),
    # 9. Woven sack
    ("woven_sack", re.compile(
        r"\b(?:woven\s+(?:sacks?|bags?)|pp\s+woven|hdpe\s+(?:woven|bags?|sacks?|kattas?)|"
        r"pp\s+(?:bags?|sacks?|leno|kattas?)|raffia(?:\s+(?:bags?|sacks?))?|"
        r"cement\s+(?:bags?|kattas?)|ad\s*\*?\s*star(?:\s+bags?)?|adstar(?:\s+bags?)?|"
        r"leno\s+(?:bags?|sacks?)|(?:sugar|fertilizer|fertiliser|sand|rice|atta|urea)\s+(?:bags?|kattas?)|"
        r"bori|bora|kattas?)\b"
    ), 80),
    # 10. Plain box / carton fallback -> corrugated_box
    ("corrugated_box", re.compile(
        r"\b(?:carton\s+box(?:es)?|box(?:es)?|cartons?|peti|dabba|dibba)\b"
    ), 70),
    # 11. Bare 'bopp' (when not film/pouch)
    ("bopp_bag", re.compile(r"\bbopp\b"), 65),
]


def _normalize_category_typos(text: str) -> str:
    tokens = text.split()
    out: list[str] = []
    for tok in tokens:
        clean_tok = re.sub(r"^[^a-z0-9*]+|[^a-z0-9*]+$", "", tok)
        if clean_tok in _TYPO_CATEGORY_REPLACEMENTS:
            out.append(tok.replace(clean_tok, _TYPO_CATEGORY_REPLACEMENTS[clean_tok], 1))
        elif (
            len(clean_tok) >= 5
            and clean_tok.isalpha()
            and clean_tok not in CITY_AND_HUB_SET
            and clean_tok not in STATE_SET
            and clean_tok not in _LOCATION_NON_PLACE_GUARD
            and clean_tok not in _UNIT_WORDS_ALL
            and clean_tok not in _SCALE_WORDS
            and clean_tok not in _ORDER_VERB_CUES
        ):
            cached = _CAT_FUZZY_CACHE.get(clean_tok)
            if cached is None:
                best_t = clean_tok
                best_r = 0.0
                second_r = 0.0
                for cand in _CAT_CANONICAL_FUZZY_TARGETS:
                    if abs(len(cand) - len(clean_tok)) > 2:
                        continue
                    r = _fuzzy_ratio(clean_tok, cand)
                    if r > best_r:
                        second_r = best_r
                        best_r = r
                        best_t = cand
                    elif r > second_r:
                        second_r = r
                cached = best_t if (best_r >= 84.0 and (best_r - second_r) >= 4.0) else clean_tok
                _CAT_FUZZY_CACHE[clean_tok] = cached
            out.append(tok.replace(clean_tok, cached, 1) if cached != clean_tok else tok)
        else:
            out.append(tok)
    return " ".join(out)


def _extract_category(doc: NormalizedDoc, has_ply: bool) -> tuple[str, str, list[str]]:
    """Return (category, state, conflict_candidates)."""
    cat_text = _normalize_category_typos(doc.work_lower)

    # Check explicit 'bopp film' exclusion before scoring
    is_bopp_film = bool(re.search(r"\bbopp\s+(?:[a-z]+\s+){0,1}?(?:film|films|wrap|wraps|roll|rolls|tape)\b", cat_text))

    hits: list[tuple[str, int]] = []
    seen_cats: set[str] = set()
    for cat, rx, prio in _CATEGORY_RULES:
        if cat == "bopp_bag" and is_bopp_film:
            continue
        if rx.search(cat_text):
            if cat not in seen_cats:
                hits.append((cat, prio))
                seen_cats.add(cat)

    if hits:
        hits.sort(key=lambda x: x[1], reverse=True)
        top_cat, top_prio = hits[0]
        if len(hits) > 1 and (top_prio - hits[1][1]) <= 3:
            return top_cat, "CONFLICT", [c for c, _ in hits[:2]]
        return top_cat, "CLEAN", []

    # Tier 2: Fuzzy token similarity against domain vocabulary
    tokens = [t for t in re.findall(r"[a-z]{4,}", cat_text)]
    best_cat: str | None = None
    best_score = 0.0
    second_score = 0.0
    for tok in tokens:
        for cat, vocab in _CATEGORY_CANONICAL_VOCAB.items():
            for word in vocab:
                score = _fuzzy_ratio(tok, word)
                if score >= 84.0 and score > best_score:
                    second_score = best_score
                    best_score = score
                    best_cat = cat
                elif score >= 84.0 and cat != best_cat and score > second_score:
                    second_score = score

    if best_cat is not None:
        if second_score >= 84.0 and abs(best_score - second_score) < 3.0:
            return best_cat, "CONFLICT", [best_cat]
        return best_cat, "CLEAN", []

    # Weak domain fallback cues
    if has_ply:
        return "corrugated_box", "CLEAN", []
    if re.search(r"\b(?:bags?|sacks?)\b", cat_text):
        return "woven_sack", "UNRESOLVED", []
    if re.search(r"\b(?:rolls?|wrap|sheet)\b", cat_text):
        return "film", "UNRESOLVED", []

    return "corrugated_box", "UNRESOLVED", []


# ---------------------------------------------------------------------------
# Tier 1 + Tier 2: Quantity & Unit Extraction
# ---------------------------------------------------------------------------

@dataclass
class QtyCandidate:
    value: int | float
    unit: str | None
    explicit_unit: bool
    attached_container: bool
    ws: int
    we: int
    score: float = 0.0


# Matches numeric + optional range + optional scale(s) + optional unit/container
_SCALE_ALTS = (
    r"crores?|cr|karod|karor|lakhs?|lacs?|lk|lkh|million|mn|"
    r"hazaar|hazar|hzar|hajar|thousand|hundred|sau|so|k|l"
)
_WORD_NUM_ALTS = "|".join(sorted(_UNIT_WORDS_ALL.keys(), key=len, reverse=True))
_UNIT_ALTS = "|".join(sorted(_ORDER_UNIT_WORDS.keys(), key=len, reverse=True))
_CONTAINER_ALTS = "|".join(sorted(_COUNT_CONTAINER_WORDS, key=len, reverse=True))

_COMPOUND_EN_WORD = (
    r"(?:twenty|thirty|forty|fourty|fifty|sixty|seventy|eighty|ninety)"
    r"[\s\-]+(?:one|two|three|four|five|six|seven|eight|nine)"
)
_BARE_HUNDRED_WORD = r"(?:hundred|sau)"
_NUM_OR_WORD = rf"(?:\d+(?:\.\d+)?|\b(?:{_COMPOUND_EN_WORD}|{_WORD_NUM_ALTS}|{_BARE_HUNDRED_WORD})\b)"
_SCALE_OPT = rf"(?:\s*(?:{_SCALE_ALTS})\b)?"

_QTY_CANDIDATE_RE = re.compile(
    rf"(?P<expr>"
    rf"(?:(?:sawa|paune|saade|sadhe)\s+)?{_NUM_OR_WORD}"
    rf"(?:\s*(?:{_SCALE_ALTS})\b(?:\s+{_NUM_OR_WORD}\s*(?:{_SCALE_ALTS})\b)*)?"
    rf"(?:\s*(?:-|to)\s*{_NUM_OR_WORD}(?:\s*(?:{_SCALE_ALTS})\b)?)?"
    rf")"
    rf"(?:\s+(?P<after_word>[a-z]+))?",
    re.IGNORECASE,
)


def _extract_quantity_and_unit(
    doc: NormalizedDoc, category: str
) -> tuple[int | float | None, str | None, str, list[QtyCandidate]]:
    """Extract order quantity & unit using Tier 1 rules + Tier 2 tie-breaker."""
    wl = doc.work_lower
    # Blank out masked spans (1:1 aligned) so trailing digits like 'm2 - 8 mt'
    # never swallow adjacent real quantities into a masked range match.
    qty_wl = "".join(" " if doc.mask[i] else ch for i, ch in enumerate(wl))
    candidates: list[QtyCandidate] = []
    standalone_unit: str | None = None

    for m in _QTY_CANDIDATE_RE.finditer(qty_wl):
        es, ee = m.start("expr"), m.end("expr")
        if doc.is_masked(es, ee):
            continue

        expr_raw = qty_wl[es:ee].strip()
        after_word = (m.group("after_word") or "").lower()
        after_s = m.start("after_word") if m.group("after_word") else ee
        after_e = m.end("after_word") if m.group("after_word") else ee

        # Reject if expression ends immediately inside a masked unit/trap
        if m.group("after_word") and doc.is_masked(after_s, after_e):
            # Could still be bare qty before a masked trap (e.g. "500" before "25 kg")
            after_word = ""

        # Guard: 'L' suffix as lakh vs liquid litre
        if re.search(r"\d\s*l$", expr_raw):
            if after_word in _LIQUID_CAPACITY_AFTER_L:
                continue
            look_after = wl[ee : min(len(wl), ee + 40)].split()[:3]
            raw_suffix = doc.raw_slice(max(es, ee - 1), ee)
            is_upper_l = raw_suffix == "L"
            explicit_count_after = (
                after_word in _ORDER_UNIT_WORDS
                or after_word in _COUNT_CONTAINER_WORDS
            )
            if not explicit_count_after and any(w in _LIQUID_CAPACITY_AFTER_L for w in look_after):
                continue
            has_unit_ctx = (
                explicit_count_after
                or any(w in _ORDER_UNIT_WORDS or w in _COUNT_CONTAINER_WORDS for w in look_after)
            )
            if not has_unit_ctx and not is_upper_l:
                continue

        # Guard: 'so' as '100' only after digit or number word
        if re.search(r"\bso$", expr_raw):
            parts = expr_raw.split()
            if len(parts) < 2 or (
                not re.fullmatch(r"\d+(?:\.\d+)?", parts[-2])
                and parts[-2] not in _UNIT_WORDS_ALL
            ):
                continue

        if expr_raw in {"hundred", "sau"}:
            if after_word not in _ORDER_UNIT_WORDS and after_word not in _COUNT_CONTAINER_WORDS:
                continue

        # Guard: bare Hindi/English word numbers without scale
        expr_tokens = re.findall(r"[a-z]+|\d+(?:\.\d+)?", expr_raw)
        has_digit = any(re.fullmatch(r"\d+(?:\.\d+)?", t) for t in expr_tokens)
        has_scale = any(t in _SCALE_WORDS or t == "l" for t in expr_tokens)

        if not has_digit and not has_scale:
            # Bare word number ('do', 'ek', 'teen', 'one', 'five'...)
            # ONLY allow if immediately followed by an explicit order unit or packaging noun
            if after_word not in _ORDER_UNIT_WORDS and after_word not in _COUNT_CONTAINER_WORDS:
                continue

        # Guard against decimals/percentages or numeric denominators ("180/140"),
        # while allowing field-separator slashes ("90gsm/35,000 pcs", "bag/30 rolls")
        if es > 0 and wl[es - 1] in (".", "%"):
            continue
        if es > 0 and wl[es - 1] == "/":
            if es >= 2 and wl[es - 2].isdigit() and not doc.mask[es - 2]:
                continue
            if re.search(r"(?:rs\.?|inr|₹)\s*/$", wl[max(0, es - 6) : es]):
                continue

        val = parse_indian_number_span(expr_raw)
        if val is None or val <= 0:
            continue

        # Determine attached unit if after_word is unmasked
        attached_unit: str | None = None
        explicit_unit = False
        attached_container = False
        full_end = ee

        ton_next_m = re.match(r"^\s+([a-z]+)", wl[after_e:]) if after_word in {"ton", "tons", "tonne", "tonnes"} else None
        ton_is_container_mod = bool(
            ton_next_m
            and ton_next_m.group(1) in {"bag", "bags", "sack", "sacks", "fibc", "jumbo"}
            and (val > 5 or has_scale)
        )

        if ton_is_container_mod and not doc.is_masked(after_s, after_e):
            attached_unit = "pcs"
            attached_container = True
            full_end = after_e + len(ton_next_m.group(0))
        elif after_word in _ORDER_UNIT_WORDS and not doc.is_masked(after_s, after_e):
            attached_unit = _ORDER_UNIT_WORDS[after_word]
            explicit_unit = True
            full_end = after_e
        elif after_word in _COUNT_CONTAINER_WORDS and not doc.is_masked(after_s, after_e):
            attached_unit = "pcs"
            attached_container = True
            full_end = after_e
        else:
            # Look ahead 1-2 words for unit after adjectives (e.g. "5000 bopp bags")
            look = wl[ee : min(len(wl), ee + 40)]
            look_m = re.match(r"^(?:\s+[a-z0-9*.-]+){0,2}\s+(" + _UNIT_ALTS + r")\b", look)
            if look_m:
                u_tok = look_m.group(1)
                u_ws = ee + look_m.start(1)
                u_we = ee + look_m.end(1)
                after_u = re.match(r"^\s+([a-z]+)", wl[u_we:])
                is_ton_bag_mod = bool(
                    u_tok in {"ton", "tons", "tonne", "tonnes"}
                    and after_u
                    and after_u.group(1) in {"bag", "bags", "sack", "sacks", "fibc", "jumbo"}
                )
                if not is_ton_bag_mod and not doc.is_masked(u_ws, u_we):
                    attached_unit = _ORDER_UNIT_WORDS[u_tok]
                    explicit_unit = True

        # Check context around candidate for Tier 2 scoring
        ctx_left = wl[max(0, es - 30) : es].split()
        ctx_right = wl[full_end : min(len(wl), full_end + 30)].split()
        nearby = set(ctx_left[-4:] + ctx_right[:4])

        score = 0.0
        if explicit_unit:
            score += 50.0
        if attached_container:
            score += 45.0 if val >= 50 else 35.0
        if has_scale:
            score += 20.0
        if nearby & _ORDER_VERB_CUES:
            score += 25.0
        if attached_unit == "mt" or (attached_unit is None and category == "film"):
            if 0.5 <= val <= 5000:
                score += 15.0
        elif attached_unit == "kg":
            if val >= 10:
                score += 15.0
        else:
            if val >= 50:
                score += 15.0
            elif val <= 10 and not explicit_unit and not attached_container:
                score -= 35.0

        # Penalize if immediately preceded by "no." / "ref" / "code" / "model" / "grade" / "type"
        if ctx_left and ctx_left[-1] in {"no", "no.", "ref", "code", "model", "grade", "type", "item", "sr", "id"}:
            score -= 60.0

        if score >= -10.0:
            candidates.append(
                QtyCandidate(
                    value=val,
                    unit=attached_unit,
                    explicit_unit=explicit_unit,
                    attached_container=attached_container,
                    ws=es,
                    we=full_end,
                    score=score,
                )
            )

    # Check if any unmasked explicit unambiguous order unit exists even when no quantity exists
    for m in re.finditer(rf"\b({_UNIT_ALTS})\b", wl):
        u_tok = m.group(1)
        if u_tok not in _STANDALONE_UNAMBIGUOUS_UNITS:
            continue
        if doc.is_masked(m.start(), m.end()):
            continue
        if u_tok in {"ton", "tons", "tonne", "tonnes"}:
            after_u = re.match(r"^\s+([a-z]+)", wl[m.end() :])
            if after_u and after_u.group(1) in {"bag", "bags", "sack", "sacks", "fibc", "jumbo"}:
                continue
        standalone_unit = _ORDER_UNIT_WORDS[u_tok]
        break

    if not candidates:
        return None, standalone_unit, "CLEAN" if standalone_unit is None else "UNRESOLVED", []

    if len(candidates) == 1:
        best = candidates[0]
        doc.mask_span(best.ws, best.we)
        unit = best.unit
        if unit is None:
            unit = "pcs" if category in DISCRETE_CATEGORIES else "kg"
        state = "CLEAN"
        if (unit == "mt" and best.value > 50000) or best.value > 100_000_000:
            state = "FLAGGED"
        return best.value, unit, state, candidates

    # Tier 2 tie-breaker across multiple competing unmasked numeric candidates
    if category in DISCRETE_CATEGORIES and any(
        (c.unit == "pcs" or c.attached_container) and c.value >= 100 for c in candidates
    ):
        for c in candidates:
            if c.unit == "kg" and c.value <= 50:
                c.score -= 40.0

    candidates.sort(key=lambda c: (c.score, c.explicit_unit, c.value), reverse=True)
    best = candidates[0]
    second = candidates[1]
    doc.mask_span(best.ws, best.we)
    unit = best.unit
    if unit is None:
        unit = "pcs" if category in DISCRETE_CATEGORIES else "kg"

    # Flag as CONFLICT if top two are very close in score
    state = "CONFLICT" if abs(best.score - second.score) < 10.0 else "FLAGGED"
    return best.value, unit, state, candidates


# ---------------------------------------------------------------------------
# Tier 1 + Tier 2: Location Extraction (Gazetteer + Cues + Residual Scorer)
# ---------------------------------------------------------------------------

_LOCATION_NON_PLACE_GUARD = frozenset(
    {
        "cement", "rice", "sugar", "atta", "flour", "wheat", "oil", "water",
        "milk", "ghee", "food", "pharma", "medicine", "cosmetic", "cosmetics",
        "chemical", "chemicals", "fertilizer", "fertiliser", "garment",
        "garments", "textile", "ecommerce", "e-commerce", "packaging",
        "packing", "pack", "roll", "rolls", "stock", "bulk", "kg", "kgs",
        "mt", "ton", "tons", "tonne", "tonnes", "pcs", "pc", "pieces",
        "order", "orders", "quote", "quotation", "rate", "rates", "price",
        "prices", "best", "lowest", "cheap", "urgent", "urgently", "asap",
        "immediate", "immediately", "fast", "quick", "today", "tomorrow",
        "print", "printing", "printed", "plain", "virgin", "recycled",
        "kraft", "lamination", "laminated", "wrapping", "wrap", "shrink",
        "stretch", "shipping", "delivery", "deliver", "dispatch", "export",
        "domestic", "industrial", "commercial", "retail", "wholesale",
        "factory", "warehouse", "godown", "shop", "store", "company",
        "industry", "use", "purpose", "supply", "sample", "samples",
        "trial", "requirement", "required", "need", "needed", "want", "wanted",
        "chahiye", "chaiye", "chaie", "chahie", "chye", "chahiy", "lagna",
        "lagega", "milega", "batao", "bataye", "bataiye", "bhav", "jaldi",
        "joiye", "pahije", "chahida", "lena", "padega", "avashyak", "sathi",
        "sir", "bhai", "bhaiya", "ji", "please", "pls", "plz", "thanks", "thank",
        "regards", "available", "availability", "supplier", "local", "preferred",
        "manufacturer", "direct", "certified", "landed", "pickup", "possible",
        "cylinder", "cost", "extra", "window", "patching", "foiling", "aqua",
        "coating", "liner", "inserted", "hemmed", "top", "bottom", "duffle",
        "spout", "partition", "included", "within", "saade", "sadhe", "sawa",
        "paune", "quarter", "pallet", "dest", "city", "cif", "fob", "fwd",
        "qty", "spec", "item", "use", "enquiry", "inquiry",
        "met", "metpet", "manual", "braille", "uncoated", "coated", "glossy",
        "matte", "matt", "gloss", "tear", "notch", "gusseted", "stabilized",
        "foil", "gold", "silver", "pan", "kya", "hai", "ho", "hain", "humko",
        "gst", "ex", "only", "both", "all", "good", "quality", "heavy",
        "duty", "grade", "standard", "custom", "customized", "customised",
        "size", "sizes", "color", "colour", "colors", "colours", "white",
        "black", "brown", "clear", "transparent", "natural", "blue", "red",
        "green", "yellow", "bag", "bags", "sack", "sacks", "box", "boxes",
        "carton", "cartons", "pouch", "pouches", "film", "films", "fibc",
        "jumbo", "bopp", "woven", "hdpe", "ldpe", "lldpe", "pp", "pet",
        "bopet", "cpp", "pvc", "duplex", "mono", "monocarton", "corrugated",
        "ply", "gsm", "mic", "micron", "microns", "capacity", "swl", "load",
        "weight", "wt", "hsn", "bf", "monthly", "weekly", "daily", "annual",
        "regular", "one", "two", "three", "four", "five", "six", "ten",
        "lakh", "lac", "hazaar", "hazar", "crore", "cr", "me", "mein", "main",
        "for", "to", "at", "in", "from", "of", "and", "or", "with", "without",
        "per", "on", "by", "the", "a", "an", "is", "are", "this", "that",
        "you", "we", "me", "us", "our", "my", "your", "have", "has", "can",
        "will", "would", "could", "should", "do", "let", "know", "send",
        "give", "tell", "share", "provide", "check", "confirm", "ready",
        "confirming", "approx", "approximately", "about", "around", "min",
        "max", "minimum", "maximum", "moq", "each", "nos", "no", "units",
        "unit", "bori", "bora", "katta", "kattas", "peti", "dabba", "msg", "whatsapp", "call",
        "contact", "details", "info", "specification", "specs", "spec",
        "material", "powder", "granules", "liquid", "tea", "coffee", "salt",
        "spices", "masala", "snacks", "namkeen", "seeds", "seed", "sand",
        "gravel", "resin", "polymer", "detergent", "soap", "hardware",
        "electronics", "auto", "parts", "fruits", "vegetables", "agro",
        "dairy", "poultry", "feed", "cattle", "fish", "meat", "frozen",
        "bakery", "confectionery", "garment", "apparel", "footwear",
        "earliest", "present", "advance", "time", "once", "least", "most",
        "first", "next", "last", "every", "some", "any", "more", "less",
        "high", "low", "great", "same", "other", "another",
        "own", "such", "very", "much", "many", "also", "even", "still",
        "just", "well", "here", "there", "where", "when", "why", "how",
        "what", "which", "who", "whom", "whose", "make", "get", "take",
        "put", "keep", "see", "come", "go", "try", "ask", "work", "sell",
        "pay", "receive", "process", "finalize", "start", "begin", "complete",
        "finish", "reach", "arrive", "home", "office", "site", "door",
        "doorstep", "end", "month", "week", "year", "day", "days",
        "weeks", "months", "years", "january", "february", "march", "april",
        "may", "june", "july", "august", "september", "october", "november",
        "december", "monday", "tuesday", "wednesday", "thursday", "friday",
        "saturday", "sunday", "diwali", "holi", "festival", "season",
        "summer", "winter", "monsoon", "gidc", "midc", "sez", "area",
        "zone", "phase", "sector", "road", "nagar",
    }
)

_ORIGIN_DEST_RE = re.compile(
    r"\b(?:dispatch(?:ed)?\s+from|ship(?:ped)?\s+from|pickup\s+from|ex[\s\-]?factory|origin|from)\s+"
    r"([a-z][a-z\s.\-]{1,35}?)\s+(?:to|till|upto|->)\s+([a-z][a-z\s.\-]{1,35})"
)
_EN_DEST_CUE_RE = re.compile(
    r"\b(?:delivery|deliver|dispatch|ship|send|destination|dest|location|loc|city|supply|cif)\s*"
    r"(?:to|at|in|for|[:=\-])?\s+([a-z][a-z\s\-]{1,35})"
)
_DELIVERY_COLON_PREFIX_RE = re.compile(
    r"(?:^|[|\n;])\s*([a-z][a-z\s\-]{2,25}?)\s+delivery\s*:"
)
_EN_PREP_RE = re.compile(
    r"\b(?:at|in|to|for)\s+([a-z][a-z\-]{2,25}(?:\s+[a-z\-]{2,20})?)"
)
_HI_POST_RE = re.compile(
    r"\b([a-z][a-z\-]{2,25}(?:\s+[a-z\-]{2,20})?)\s+"
    r"(?:me|mein|ma|m|main|pe|par|ke\s+liye|bhejna|bhejo|bhejdo|bhijwana|bhijwao|sathi)\b"
)


_PLACE_PREFIX_MODIFIERS = frozenset(
    {
        "new", "old", "greater", "navi", "port", "sri",
        "east", "west", "north", "south", "central", "upper", "lower",
    }
)


def _clean_location_surface(span: str) -> str:
    s = span.strip(" \t\r\n,;:-.!?/\\|()[]{}\"'")
    s = re.sub(r"\s+", " ", s)
    return s


def _is_valid_place_candidate(clean_lower: str) -> bool:
    if not clean_lower or len(clean_lower) < 2:
        return False
    tokens = clean_lower.split()
    if len(tokens) > 3:
        return False
    if all(t in _PLACE_PREFIX_MODIFIERS for t in tokens):
        return False
    if all(t in _LOCATION_NON_PLACE_GUARD for t in tokens):
        return False
    if any(t in _LOCATION_NON_PLACE_GUARD for t in tokens):
        return False
    if any(ch.isdigit() for ch in clean_lower):
        return False
    return True


def _truncate_at_stopword(doc: NormalizedDoc, ws: int, we: int) -> tuple[int, int] | None:
    """Trim candidate span at first stopword/punctuation/masked boundary."""
    sub = doc.work_lower[ws:we]
    # Cut at comma/newline/slash/masked char
    cut = len(sub)
    for idx in range(len(sub)):
        if doc.mask[ws + idx] or sub[idx] in (",", ";", "|", "\n", "/", "(", ")"):
            cut = idx
            break
    sub = sub[:cut]
    words = list(re.finditer(r"[a-z\-]+", sub))
    if not words:
        return None
    kept_words: list[re.Match[str]] = []
    for wm in words:
        w = wm.group(0)
        if w in _LOCATION_NON_PLACE_GUARD or w in _STATE_ABBR:
            break
        # Stop if hit a known state after already having >=1 non-modifier word (e.g. "Silchar Assam")
        if any(kw.group(0) not in _PLACE_PREFIX_MODIFIERS for kw in kept_words) and w in STATE_SET:
            break
        kept_words.append(wm)
        if len(kept_words) >= 3:
            break
    # Strip trailing standalone modifiers (e.g. "Pune new" -> "Pune", "new" alone -> empty)
    while kept_words and kept_words[-1].group(0) in _PLACE_PREFIX_MODIFIERS:
        kept_words.pop()
    if not kept_words:
        return None
    return (ws + kept_words[0].start(), ws + kept_words[-1].end())


def _find_gazetteer_hits(doc: NormalizedDoc) -> list[tuple[str, int, int, bool]]:
    """Return list of (term_lower, ws, we, is_state) for unmasked gazetteer hits."""
    wl = doc.work_lower
    hits: list[tuple[str, int, int, bool]] = []
    used = bytearray(len(wl))

    for term in ALL_GAZETTEER_TERMS:
        is_state = term in STATE_SET and term not in CITY_AND_HUB_SET
        start = 0
        tlen = len(term)
        while True:
            idx = wl.find(term, start)
            if idx == -1:
                break
            end = idx + tlen
            start = idx + 1
            # Word boundaries
            if idx > 0 and (wl[idx - 1].isalnum() or wl[idx - 1] == "_"):
                continue
            if end < len(wl) and (wl[end].isalnum() or wl[end] == "_"):
                continue
            if doc.is_masked(idx, end) or any(used[idx:end]):
                continue

            # Ambiguous short Hindi/English word guard (e.g. "ho gaya")
            if term in _AMBIGUOUS_CITY_WORDS:
                raw_tok = doc.raw_slice(idx, end)
                is_cap = bool(raw_tok and raw_tok[0].isupper())
                prev_words = wl[max(0, idx - 20) : idx].split()
                prev_w = prev_words[-1] if prev_words else ""
                next_words = wl[end : min(len(wl), end + 20)].split()
                next_w = next_words[0].strip(",.") if next_words else ""
                has_cue = (
                    prev_w in {"to", "at", "in", "from", "delivery", "location", "dispatch"}
                    or next_w in {"me", "mein", "bihar", "rajasthan", "gujarat", "mp", "hp", "up"}
                    or (idx > 0 and wl[max(0, idx - 3) : idx].rstrip().endswith(","))
                )
                if term == "gaya" and prev_w in _HINDI_GAYA_PREV:
                    continue
                if not is_cap and not has_cue:
                    continue

            for k in range(idx, end):
                used[k] = 1
            hits.append((term, idx, end, is_state))

    return hits


def _extract_location(doc: NormalizedDoc) -> tuple[str | None, str]:
    """Extract buyer's clean surface delivery location using Tier 1 + Tier 2."""
    wl = doc.work_lower

    # 1. Origin vs Destination guard: "from X to Y" -> mask X, prefer Y
    for m in _ORIGIN_DEST_RE.finditer(wl):
        if doc.is_masked(m.start(), m.end()):
            continue
        # Mask origin group 1 so gazetteer won't pick origin
        doc.mask_span(m.start(1), m.end(1))
        dest_span = _truncate_at_stopword(doc, m.start(2), m.end(2))
        if dest_span:
            surface = _clean_location_surface(doc.raw_slice(*dest_span))
            if _is_valid_place_candidate(surface.lower()):
                return surface, "CLEAN"

    # Also mask explicit "ex-factory <Place>" / "ex <Place>" origin if another place exists
    ex_m = re.search(r"\bex[\s\-]?(?:factory|works|plant)\s+([a-z][a-z\-]{2,25})", wl)
    if ex_m:
        doc.mask_span(ex_m.start(), ex_m.end())

    # 2. Gazetteer matching on unmasked text
    gaz_hits = _find_gazetteer_hits(doc)
    city_hits = [h for h in gaz_hits if not h[3]]
    state_hits = [h for h in gaz_hits if h[3]]

    # Special rule: "<UnseenCity>, <KnownState>" or "<UnseenCity> <KnownState>"
    # e.g., "Silchar, Assam" -> must extract "Silchar", NOT "Assam"!
    for st_term, st_ws, st_we, _ in state_hits:
        before = wl[:st_ws].rstrip()
        has_comma = before.endswith(",")
        comma_pos = len(before) - 1 if has_comma else len(before)
        seg_start = (
            max(
                before.rfind(",", 0, comma_pos) + 1,
                before.rfind("-", 0, comma_pos) + 1,
                before.rfind("\n", 0, comma_pos) + 1,
            )
            if has_comma
            else max(0, comma_pos - 35)
        )
        cand_raw = wl[seg_start:comma_pos]
        if any(seg_start <= c_ws and c_we <= comma_pos for _, c_ws, c_we, _ in city_hits):
            continue
        words = [
            wm
            for wm in re.finditer(r"[a-z\-]+", cand_raw)
            if not doc.is_masked(seg_start + wm.start(), seg_start + wm.end())
        ]
        place_words: list[re.Match[str]] = []
        max_w = 2 if has_comma else 1
        for wm in reversed(words):
            w = wm.group(0)
            if w in _LOCATION_NON_PLACE_GUARD or len(w) < 3:
                break
            if not has_comma:
                raw_w = doc.raw_slice(seg_start + wm.start(), seg_start + wm.end())
                if not (raw_w and raw_w[0].isupper()):
                    break
            place_words.append(wm)
            if len(place_words) >= max_w:
                break
        if place_words:
            place_words.reverse()
            p_ws = seg_start + place_words[0].start()
            p_we = seg_start + place_words[-1].end()
            surface = _clean_location_surface(doc.raw_slice(p_ws, p_we))
            if _is_valid_place_candidate(surface.lower()):
                return surface, "CLEAN"

    # Also check "<UnseenCity>, <STATE_ABBR>" like "Silchar, AS" or "Vapi, GJ"
    for abbr_m in re.finditer(r",\s*\b(" + "|".join(sorted(_STATE_ABBR)) + r")\b", wl):
        comma_pos = abbr_m.start()
        seg_start = max(
            wl.rfind(",", 0, comma_pos) + 1,
            wl.rfind("-", 0, comma_pos) + 1,
            wl.rfind("|", 0, comma_pos) + 1,
            wl.rfind("/", 0, comma_pos) + 1,
            wl.rfind(":", 0, comma_pos) + 1,
            0,
        )
        words = [
            wm
            for wm in re.finditer(r"[a-z\-]+", wl[seg_start:comma_pos])
            if not doc.is_masked(seg_start + wm.start(), seg_start + wm.end())
        ]
        place_words = []
        for wm in reversed(words):
            w = wm.group(0)
            if w in _LOCATION_NON_PLACE_GUARD or len(w) < 3:
                break
            place_words.append(wm)
            if len(place_words) >= 2:
                break
        if place_words:
            place_words.reverse()
            p_ws = seg_start + place_words[0].start()
            p_we = seg_start + place_words[-1].end()
            surface = _clean_location_surface(doc.raw_slice(p_ws, p_we))
            if _is_valid_place_candidate(surface.lower()):
                return surface, "CLEAN"

    if city_hits:
        # Collapse redundant "<Prefix> <City>, <City>" (e.g. "New Delhi, Delhi")
        # and "<City>, Goa" / "Goa, Goa" where trailing "Goa" is the state name.
        filtered_cities = []
        for idx_h, (term, c_ws, c_we, is_st) in enumerate(city_hits):
            is_redundant_base = False
            for idx_o, (o_term, o_ws, o_we, _) in enumerate(city_hits):
                if idx_o != idx_h:
                    between = wl[o_we:c_ws].strip()
                    if len(o_term.split()) > len(term.split()) and term in o_term.split() and between in {"", ",", "-", "/"}:
                        is_redundant_base = True
                        break
                    if term == "goa" and o_we < c_ws and between == ",":
                        is_redundant_base = True
                        break
            if not is_redundant_base:
                filtered_cities.append((term, c_ws, c_we, is_st))
        if filtered_cities:
            city_hits = filtered_cities

        # Prefer city adjacent to destination cue or rightmost city
        scored_cities: list[tuple[float, int, str]] = []
        for term, c_ws, c_we, _ in city_hits:
            s = float(c_ws) * 0.001 + len(term.split()) * 0.5
            ctx_l = wl[max(0, c_ws - 25) : c_ws].split()
            ctx_r = wl[c_we : min(len(wl), c_we + 25)].split()
            if ctx_l and ctx_l[-1] in {"to", "at", "in", "for", "delivery", "deliver", "dispatch", "destination", "location", "loc", "cif"}:
                s += 20.0
            if ctx_r and ctx_r[0] in {"me", "mein", "m", "main", "pe", "par", "bhejna", "bhejo"}:
                s += 20.0
            # Industrial/city preferred slightly over broad country if both appear ("Dubai UAE" -> Dubai)
            if term in _INDIAN_CITIES_AND_HUBS:
                s += 2.0
            scored_cities.append((s, c_ws, doc.raw_slice(c_ws, c_we)))
        scored_cities.sort(key=lambda x: x[0], reverse=True)
        return _clean_location_surface(scored_cities[0][2]), "CLEAN"

    # 3. Syntactic cues for unseen cities (replace masked chars with '#' so \s+ never bridges masked qty/units)
    loc_wl = "".join("#" if doc.mask[i] else ch for i, ch in enumerate(wl))
    for rx in (_DELIVERY_COLON_PREFIX_RE, _EN_DEST_CUE_RE, _HI_POST_RE, _EN_PREP_RE):
        for m in rx.finditer(loc_wl):
            cs, ce = m.start(1), m.end(1)
            if cs >= ce or doc.mask[cs]:
                continue
            if rx is _HI_POST_RE:
                # Trim leading non-place words ("chahiye Bulandshahr ma" -> "Bulandshahr")
                hi_words = list(re.finditer(r"[a-z\-]+", loc_wl[cs:ce]))
                while hi_words and (hi_words[0].group(0) in _LOCATION_NON_PLACE_GUARD or hi_words[0].group(0) in _STATE_ABBR):
                    hi_words.pop(0)
                if not hi_words:
                    continue
                cs = cs + hi_words[0].start()
            span = _truncate_at_stopword(doc, cs, ce)
            if not span:
                continue
            surface = _clean_location_surface(doc.raw_slice(*span))
            sl = surface.lower()
            if len(sl) >= 3 and _is_valid_place_candidate(sl):
                return surface, "CLEAN"

    # 4. Tier 2: Residual-Token Location Scorer (unmasked trailing / comma-delimited spans
    #    and fuzzy gazetteer matching strictly gated to len >= 5 and similarity >= 88)
    residual_candidates: list[tuple[float, str]] = []
    # Scan single unmasked tokens AND contiguous unmasked bigrams so a masked neighbor
    # (e.g. 'gsm', 'pcs', 'mic') never blocks a trailing city like '65 gsm Barpeta'.
    unmasked_toks = [
        tm
        for tm in re.finditer(r"\b[a-z][a-z\-]{1,25}\b", wl)
        if not doc.is_masked(tm.start(), tm.end())
    ]
    cand_spans: list[tuple[int, int]] = []
    for idx_t, tm in enumerate(unmasked_toks):
        if tm.end() - tm.start() >= 3:
            cand_spans.append((tm.start(), tm.end()))
        if idx_t + 1 < len(unmasked_toks):
            tm2 = unmasked_toks[idx_t + 1]
            between = wl[tm.end() : tm2.start()]
            if between and between.strip() == "" and not doc.is_masked(tm.start(), tm2.end()):
                cand_spans.append((tm.start(), tm2.end()))

    for ws, we in cand_spans:
        span = _truncate_at_stopword(doc, ws, we)
        if not span:
            continue
        sws, swe = span
        surface = _clean_location_surface(doc.raw_slice(sws, swe))
        sl = surface.lower()
        if not _is_valid_place_candidate(sl) or len(sl) < 3:
            continue

        # Fuzzy gazetteer check (strictly len >= 5 and ratio >= 88)
        best_fuzz = 0.0
        if len(sl) >= 5 and " " not in sl:
            for term in FUZZY_GAZETTEER_TERMS:
                if abs(len(term) - len(sl)) > 2:
                    continue
                r = _fuzzy_ratio(sl, term)
                if r >= 88.0 and r > best_fuzz:
                    best_fuzz = r

        score = 0.0
        if best_fuzz >= 88.0:
            score += 60.0 + (best_fuzz - 88.0)

        # Comma / hyphen / trailing position signals
        left_ch = wl[:sws].rstrip()
        right_ch = wl[swe:].lstrip()
        at_trailing_end = len(right_ch.strip(" .!?")) == 0
        after_delim = bool(left_ch and left_ch[-1] in (",", "-", ":", "/", "|"))
        toks_raw = surface.split()
        is_capitalized = all(bool(t and t[0].isupper()) for t in toks_raw)

        if at_trailing_end:
            score += 20.0
        if after_delim:
            score += 18.0
        if is_capitalized:
            score += 12.0
        if len(toks_raw) >= 2 and is_capitalized:
            score += 8.0

        # Accept if fuzzy gazetteer hit, capitalized proper noun at boundary,
        # or clean trailing place span right after a structured delimiter ('/', '|', ':')
        after_struct_delim = bool(left_ch and left_ch[-1] in ("/", "|", ":"))
        if best_fuzz >= 88.0 or (is_capitalized and (after_delim or at_trailing_end) and len(sl) >= 4) or (after_struct_delim and at_trailing_end and len(sl) >= 4):
            residual_candidates.append((score, surface))

    if residual_candidates:
        residual_candidates.sort(key=lambda x: x[0], reverse=True)
        return residual_candidates[0][1], "FLAGGED" if len(residual_candidates) > 1 else "CLEAN"

    # 5. State fallback ONLY when no city or unseen city was found
    if state_hits:
        _, s_ws, s_we, _ = state_hits[-1]
        return _clean_location_surface(doc.raw_slice(s_ws, s_we)), "CLEAN"

    # Check if unexplained non-stopword trailing tokens remain for Tier 3 escalation
    leftover_tokens = [
        wm.group(0)
        for wm in re.finditer(r"[a-z]{3,}", wl)
        if not doc.is_masked(wm.start(), wm.end())
        and wm.group(0) not in _LOCATION_NON_PLACE_GUARD
    ]
    if leftover_tokens:
        return None, "UNRESOLVED"
    return None, "CLEAN"


# ---------------------------------------------------------------------------
# Tier 3: Optional Local CPU GGUF LLM Query Manager (auto-on if model present)
# Controlled via env vars:
#   KYPSON_LLM_ENABLED=auto|1|0    (default: auto)
#   KYPSON_LLM_MODEL=/path/to.gguf (default: <repo>/models/*.gguf)
#   KYPSON_LLM_N_THREADS=4         (default: min(4, cpu_count))
#   KYPSON_LLM_N_CTX=768           (default: 768)
#   KYPSON_LLM_BATCH_BUDGET_S=0    (default: unlimited; set >0 to cap total s)
#   KYPSON_LLM_MSG_TIMEOUT_S=12.0  (real-time StoppingCriteria cap)
#   KYPSON_LLM_DEBUG=0|1           (default: 0; logs to stderr when 1)
# ---------------------------------------------------------------------------

_LLM_SYSTEM_BASE = (
    "You are an expert Indian B2B packaging RFQ extractor. "
    "Handle Hinglish and typos. Output ONLY valid JSON matching the requested keys."
)

_LLM_FIELD_RULES: dict[str, str] = {
    "category": (
        "category rules:\n"
        "- fibc: jumbo/bulk/big/ton/builder bag, tn bg, swl, 500-2000kg capacity bag\n"
        "- bopp_bag: BOPP laminated/printed woven bag (NOT film/roll)\n"
        "- woven_sack: PP/HDPE woven sack/bag, wvn sck, raffia, bori, chini/cement bag\n"
        "- pouch: stand-up, zipper, spout, retort, 3-side-seal pouch\n"
        "- film: shrink/stretch/cling/pallet wrap, BOPP/LDPE/LLDPE film or roll\n"
        "- mono_carton: duplex/folding/tuck/SBS paperboard carton (NOT corrugated)\n"
        "- corrugated_box: 3/5/7-ply corrugated/CFB/master/shipping box"
    ),
    "quantity": (
        "quantity rule: copy ONLY the exact raw order-quantity span "
        "(e.g. '2.5 lac', '40 hazaar', '1.5-2 ton', '500 pcs') or null. "
        "Ignore fill/capacity weights ('50kg', '1000 kg capacity', 'swl'), "
        "thickness ('15 mc', '25 mic', '120 gsm'), dims, rates, pincodes."
    ),
    "unit": "unit rule: order unit pcs, kg, mt, or null (never from fill/capacity weight).",
    "gsm": "gsm rule: integer GSM (20-2000) or null.",
    "micron": "micron rule: integer micron/mic/mc (5-1000) or null.",
    "location": (
        "location rule: copy ONLY the exact delivery city or country name verbatim from the message "
        "(prefer destination after 'to'/'deliver to'/'export to'), or null. "
        "Do NOT return company names (Enterprises/Packaging/Traders/Industries), person names, "
        "regions ('south india', 'pan india'), or numbers."
    ),
}

_LOC_HINT_PREV = frozenset(
    {"to", "at", "in", "for", "deliver", "delivery", "dispatch", "ship", "dest", "destination", "drop", "loc", "location"}
)
_LOC_HINT_NEXT = frozenset({"me", "mein", "pe", "par", "bhejo", "bhejna", "bhijwana"})


def _has_plausible_loc_hint(doc: NormalizedDoc) -> bool:
    """Return True if unmasked leftover text has a genuine place-like signal."""
    wl = doc.work_lower
    for wm in re.finditer(r"[a-z][a-z\-]{3,25}", wl):
        tok = wm.group(0)
        if tok in _LOCATION_NON_PLACE_GUARD or doc.is_masked(wm.start(), wm.end()):
            continue
        raw_tok = doc.raw_slice(wm.start(), wm.end())
        if raw_tok and raw_tok[0].isupper():
            return True
        left = wl[: wm.start()].rstrip()
        if left and left[-1] in (",", "-", ":", "/", "|"):
            return True
        prev_words = left.split()
        if prev_words and prev_words[-1] in _LOC_HINT_PREV:
            return True
        right_words = wl[wm.end() :].lstrip().split()
        if right_words and right_words[0].strip(",.") in _LOC_HINT_NEXT:
            return True
    return False


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return val if val > 0 else default
    except ValueError:
        return default


def _env_int(name: str, default: int, lo: int = 1, hi: int = 8192) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        return max(lo, min(hi, val))
    except ValueError:
        return default


class LocalLLMManager:
    """Thread-safe lazy llama.cpp span extractor with real CPU budget guards."""

    def __init__(self, cache_size: int = 512) -> None:
        self._lock = threading.Lock()
        self._cache_size = cache_size
        self._cache: OrderedDict[tuple[str, tuple[str, ...]], dict[str, Any]] = OrderedDict()
        self.reset()

    def reset(self) -> None:
        """Reset runtime state, cache, timers, and stats (reads env lazily)."""
        with self._lock:
            self._initialized = False
            self._available = False
            self._disabled_reason: str | None = None
            self._llm: Any = None
            self._grammar_cls: Any = None
            self._stopping_cls: Any = None
            self._budget_start_s: float | None = None
            self._consecutive_failures = 0
            self._cache.clear()
            self._stats: dict[str, Any] = {
                "enabled_mode": os.environ.get("KYPSON_LLM_ENABLED", "auto").strip().lower() or "auto",
                "model_path": None,
                "calls": 0,
                "cache_hits": 0,
                "applied_updates": 0,
                "timeouts": 0,
                "errors": 0,
                "load_s": 0.0,
                "infer_s": 0.0,
                "disabled_reason": None,
            }

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._stats)

    def _debug(self, msg: str) -> None:
        if os.environ.get("KYPSON_LLM_DEBUG", "").strip() in {"1", "true", "yes"}:
            print(f"[kypson-llm] {msg}", file=sys.stderr, flush=True)

    def _is_enabled_by_env(self) -> bool:
        mode = os.environ.get("KYPSON_LLM_ENABLED", "auto").strip().lower()
        return mode not in {"0", "false", "no", "off"}

    def _find_model_path(self) -> str | None:
        env_path = os.environ.get("KYPSON_LLM_MODEL", "").strip()
        if env_path:
            return env_path if os.path.isfile(env_path) else None
        base_dir = os.path.dirname(os.path.abspath(__file__))
        for pattern in (
            os.path.join(base_dir, "models", "*.gguf"),
            os.path.join(os.getcwd(), "models", "*.gguf"),
        ):
            matches = sorted(glob.glob(pattern))
            if matches:
                # Prefer Qwen2.5-1.5B-Instruct Q4_K_M if multiple exist
                preferred = [m for m in matches if "qwen2.5-1.5b" in os.path.basename(m).lower()]
                return preferred[0] if preferred else matches[0]
        return None

    def _remaining_budget(self) -> float:
        raw = os.environ.get("KYPSON_LLM_BATCH_BUDGET_S", "").strip()
        if not raw:
            return float("inf")
        try:
            budget_s = float(raw)
        except ValueError:
            return float("inf")
        if budget_s <= 0:
            return float("inf")
        if self._budget_start_s is None:
            return budget_s
        return budget_s - (time.monotonic() - self._budget_start_s)

    def _lazy_load_locked(self) -> bool:
        if self._initialized:
            return self._available
        self._initialized = True

        if not self._is_enabled_by_env():
            self._disabled_reason = "env_disabled"
            self._stats["disabled_reason"] = self._disabled_reason
            return False

        model_path = self._find_model_path()
        if not model_path:
            self._disabled_reason = "model_missing"
            self._stats["disabled_reason"] = self._disabled_reason
            return False

        self._stats["model_path"] = model_path
        if self._budget_start_s is None:
            self._budget_start_s = time.monotonic()

        try:
            from llama_cpp import Llama, LlamaGrammar  # type: ignore
        except Exception as exc:
            self._disabled_reason = f"import_error:{type(exc).__name__}"
            self._stats["disabled_reason"] = self._disabled_reason
            self._debug(f"unavailable: {exc}")
            return False

        try:
            from llama_cpp import StoppingCriteriaList  # type: ignore

            self._stopping_cls = StoppingCriteriaList
        except Exception:
            self._stopping_cls = None

        n_threads = _env_int("KYPSON_LLM_N_THREADS", max(1, min(4, os.cpu_count() or 2)), lo=1, hi=64)
        n_ctx = _env_int("KYPSON_LLM_N_CTX", 768, lo=256, hi=4096)

        t0 = time.monotonic()
        try:
            self._llm = Llama(
                model_path=model_path,
                n_ctx=n_ctx,
                n_threads=n_threads,
                n_threads_batch=n_threads,
                verbose=False,
            )
            self._grammar_cls = LlamaGrammar
            self._available = True
            load_s = time.monotonic() - t0
            self._stats["load_s"] = round(load_s, 3)
            self._debug(f"loaded {os.path.basename(model_path)} in {load_s:.2f}s (threads={n_threads}, n_ctx={n_ctx})")
        except Exception as exc:
            self._llm = None
            self._available = False
            self._disabled_reason = f"load_error:{type(exc).__name__}"
            self._stats["disabled_reason"] = self._disabled_reason
            self._stats["errors"] += 1
            self._debug(f"load failed: {exc}")
        return self._available

    @staticmethod
    def _build_dynamic_gbnf(fields: list[str]) -> str:
        """Build a minimal JSON GBNF grammar restricted to the flagged keys."""
        cat_gbnf = " | ".join(f'"\\"{c}\\""' for c in CATEGORIES)
        unit_gbnf = '"\\"pcs\\"" | "\\"kg\\"" | "\\"mt\\"" | "null"'
        str_or_null = 'string | "null"'
        int_or_null = 'integer | "null"'

        field_rules: list[str] = []
        for f in fields:
            if f == "category":
                field_rules.append(f'"\\"category\\"" ":" ws ({cat_gbnf})')
            elif f == "quantity":
                field_rules.append(f'"\\"quantity\\"" ":" ws ({str_or_null})')
            elif f == "unit":
                field_rules.append(f'"\\"unit\\"" ":" ws ({unit_gbnf})')
            elif f == "gsm":
                field_rules.append(f'"\\"gsm\\"" ":" ws ({int_or_null})')
            elif f == "micron":
                field_rules.append(f'"\\"micron\\"" ":" ws ({int_or_null})')
            elif f == "location":
                field_rules.append(f'"\\"location\\"" ":" ws ({str_or_null})')

        body = ' "," ws '.join(field_rules)
        return (
            f'root ::= "{{" ws {body} ws "}}"\n'
            'ws ::= [ \\t\\n]*\n'
            'integer ::= [0-9]+\n'
            'string ::= "\\"" [^"\\\\\\n]{0,48} "\\""\n'
        )

    @staticmethod
    def _build_prompt(raw_text: str, current: dict[str, Any], fields: list[str]) -> str:
        """Build a Qwen2.5 ChatML prompt with only the rules for the flagged fields."""
        msg = " ".join(raw_text.split())[:300]
        rules = "\n".join(_LLM_FIELD_RULES[f] for f in fields if f in _LLM_FIELD_RULES)
        return (
            f"<|im_start|>system\n{_LLM_SYSTEM_BASE}\n{rules}<|im_end|>\n"
            f"<|im_start|>user\nMessage: {msg}\nReturn JSON keys: {', '.join(fields)}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

    @staticmethod
    def _merge_validated(
        raw_text: str,
        current: dict[str, Any],
        parsed: dict[str, Any],
        flagged_fields: list[str],
        field_states: dict[str, str],
    ) -> tuple[dict[str, Any], int]:
        """Conservatively merge validated LLM outputs without hallucination or blind nulling."""
        updated = dict(current)
        changes = 0
        raw_lower = raw_text.lower()

        if "category" in flagged_fields:
            cand = parsed.get("category")
            st = field_states.get("category", "FLAGGED")
            if isinstance(cand, str) and cand in CATEGORIES and cand != current.get("category"):
                if st in {"UNRESOLVED", "CONFLICT"}:
                    updated["category"] = cand
                    changes += 1

        if "quantity" in flagged_fields:
            cand = parsed.get("quantity")
            st = field_states.get("quantity", "FLAGGED")
            if isinstance(cand, str) and cand.strip():
                # Anti-hallucination guard: span tokens must appear verbatim in raw_text
                norm_cand = re.sub(r"\s+", "", cand.lower())
                norm_raw = re.sub(r"\s+", "", raw_lower)
                qty_val = parse_indian_number_span(cand) if norm_cand in norm_raw else None
                if qty_val is not None and (current.get("quantity") is None or st == "CONFLICT"):
                    updated["quantity"] = qty_val
                    changes += 1
                    # Also infer unit from the raw span when unit is missing
                    if updated.get("unit") is None:
                        cl = cand.lower()
                        if re.search(r"\b(?:mt|mts|ton|tons|tonne|tonnes)\b", cl):
                            updated["unit"] = "mt"
                        elif re.search(r"\b(?:kg|kgs|kilo|kilos|kilogram|kilograms)\b", cl):
                            updated["unit"] = "kg"
                        elif re.search(r"\b(?:pc|pcs|piece|pieces|nos|units?|bags?|boxes?|pouches|cartons?|sacks?|rolls?)\b", cl):
                            updated["unit"] = "pcs"
            elif cand is None and st == "CONFLICT":
                # Keep Tier 1+2 unless truly unresolved
                pass

        if "unit" in flagged_fields:
            cand = parsed.get("unit")
            if isinstance(cand, str) and cand in VALID_UNITS and current.get("unit") is None:
                if updated.get("quantity") is not None:
                    updated["unit"] = cand
                    changes += 1

        if "gsm" in flagged_fields:
            cand = parsed.get("gsm")
            if isinstance(cand, int) and not isinstance(cand, bool) and 20 <= cand <= 2000:
                if current.get("gsm") is None or field_states.get("gsm") == "CONFLICT":
                    updated["gsm"] = cand
                    changes += 1

        if "micron" in flagged_fields:
            cand = parsed.get("micron")
            if isinstance(cand, int) and not isinstance(cand, bool) and 5 <= cand <= 1000:
                if current.get("micron") is None or field_states.get("micron") == "CONFLICT":
                    updated["micron"] = cand
                    changes += 1

        if "location" in flagged_fields:
            cand = parsed.get("location")
            st = field_states.get("location", "FLAGGED")
            if isinstance(cand, str) and cand.strip():
                loc = _clean_location_surface(cand)
                idx = raw_lower.find(loc.lower()) if loc else -1
                if loc and idx != -1 and _is_valid_place_candidate(loc.lower()):
                    if current.get("location") is None or st == "CONFLICT":
                        updated["location"] = raw_text[idx : idx + len(loc)]
                        changes += 1

        return updated, changes

    def resolve_flagged(
        self,
        raw_text: str,
        current: dict[str, Any],
        flagged_fields: list[str],
        field_states: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Resolve only flagged/unresolved fields within real-time CPU budget guards."""
        if not flagged_fields or not self._is_enabled_by_env():
            return current

        canonical_order = ("category", "quantity", "unit", "gsm", "micron", "location")
        fields = [f for f in canonical_order if f in flagged_fields]
        if not fields:
            return current

        states = field_states or {f: "FLAGGED" for f in fields}
        cache_key = (raw_text.strip(), tuple(fields))

        with self._lock:
            if cache_key in self._cache:
                self._cache.move_to_end(cache_key)
                self._stats["cache_hits"] += 1
                cached = self._cache[cache_key]
                updated, changes = self._merge_validated(raw_text, current, cached, fields, states)
                self._stats["applied_updates"] += changes
                return updated

            if self._remaining_budget() <= 0.1:
                if self._disabled_reason is None:
                    self._disabled_reason = "budget_exhausted"
                    self._stats["disabled_reason"] = self._disabled_reason
                return current

            if not self._lazy_load_locked():
                return current

            remaining = self._remaining_budget()
            if remaining <= 0.1:
                self._disabled_reason = "budget_exhausted"
                self._stats["disabled_reason"] = self._disabled_reason
                return current

            per_msg_timeout = min(_env_float("KYPSON_LLM_MSG_TIMEOUT_S", 12.0), remaining)
            max_tokens = min(96, 16 + 16 * len(fields))
            prompt = self._build_prompt(raw_text, current, fields)
            gbnf_src = self._build_dynamic_gbnf(fields)

            timed_out = False
            t0 = time.monotonic()
            self._stats["calls"] += 1
            try:
                grammar = self._grammar_cls.from_string(gbnf_src)
                kwargs: dict[str, Any] = {
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "grammar": grammar,
                }
                if self._stopping_cls is not None:
                    deadline = t0 + per_msg_timeout

                    def _deadline_stop(_input_ids: Any, _logits: Any) -> bool:
                        nonlocal timed_out
                        if time.monotonic() >= deadline:
                            timed_out = True
                            return True
                        return False

                    kwargs["stopping_criteria"] = self._stopping_cls([_deadline_stop])

                resp = self._llm(prompt, **kwargs)
                dt = time.monotonic() - t0
                self._stats["infer_s"] = round(float(self._stats["infer_s"]) + dt, 3)

                if timed_out or dt > per_msg_timeout:
                    self._stats["timeouts"] += 1
                    self._consecutive_failures += 1
                    self._debug(f"timeout ({dt:.2f}s > {per_msg_timeout:.2f}s) fields={fields}")
                    if self._consecutive_failures >= 2:
                        self._available = False
                        self._disabled_reason = "consecutive_timeouts"
                        self._stats["disabled_reason"] = self._disabled_reason
                    return current

                raw_json = resp["choices"][0]["text"].strip()
                parsed = json.loads(raw_json)
                if not isinstance(parsed, dict):
                    return current

                self._consecutive_failures = 0
                if len(self._cache) >= self._cache_size:
                    self._cache.popitem(last=False)
                self._cache[cache_key] = parsed

                updated, changes = self._merge_validated(raw_text, current, parsed, fields, states)
                self._stats["applied_updates"] += changes
                self._debug(
                    f"ok {dt * 1000:.0f}ms fields={fields} out={raw_json} changes={changes} "
                    f"rem={self._remaining_budget():.1f}s"
                )
                return updated
            except Exception as exc:
                dt = time.monotonic() - t0
                self._stats["infer_s"] = round(float(self._stats["infer_s"]) + dt, 3)
                self._stats["errors"] += 1
                self._consecutive_failures += 1
                self._debug(f"error ({dt:.2f}s) fields={fields}: {exc}")
                if self._consecutive_failures >= 2:
                    self._available = False
                    self._disabled_reason = f"consecutive_errors:{type(exc).__name__}"
                    self._stats["disabled_reason"] = self._disabled_reason
                return current


_TIER3_FALLBACK = LocalLLMManager()


def get_llm_stats() -> dict[str, Any]:
    """Return telemetry counters for the optional local Tier 3 LLM manager."""
    return _TIER3_FALLBACK.get_stats()


def reset_llm_state() -> None:
    """Reset the optional local Tier 3 LLM manager (cache, timers, loaded model)."""
    _TIER3_FALLBACK.reset()


# ---------------------------------------------------------------------------
# Cross-Field Sanity Gate & Final Validator
# ---------------------------------------------------------------------------

def _validate_output(result: dict[str, Any]) -> dict[str, Any]:
    """Enforce exact 6 keys, enum membership, and strict types."""
    cat = result.get("category")
    if not isinstance(cat, str) or cat not in CATEGORIES:
        cat = "corrugated_box"

    qty = result.get("quantity")
    if isinstance(qty, bool) or not isinstance(qty, (int, float)):
        qty = None
    else:
        qty = _to_clean_number(float(qty))

    unit = result.get("unit")
    if not isinstance(unit, str) or unit not in VALID_UNITS:
        unit = None
    if qty is not None and unit is None:
        unit = "pcs" if cat in DISCRETE_CATEGORIES else "kg"

    gsm = result.get("gsm")
    if isinstance(gsm, bool) or not isinstance(gsm, (int, float)):
        gsm = None
    else:
        gsm_i = int(round(float(gsm)))
        gsm = gsm_i if 20 <= gsm_i <= 2000 else None

    micron = result.get("micron")
    if isinstance(micron, bool) or not isinstance(micron, (int, float)):
        micron = None
    else:
        mic_i = int(round(float(micron)))
        micron = mic_i if 5 <= mic_i <= 1000 else None

    loc = result.get("location")
    if not isinstance(loc, str):
        loc = None
    else:
        loc = _clean_location_surface(loc)
        if not loc:
            loc = None

    return {
        "category": cat,
        "quantity": qty,
        "unit": unit,
        "gsm": gsm,
        "micron": micron,
        "location": loc,
    }


def parse_rfq(text: str) -> dict:
    """Parse a messy B2B packaging RFQ message into 6 structured fields."""
    try:
        if not isinstance(text, str) or not text.strip():
            return _validate_output({})

        doc = _normalize_text(text)

        # Tier 1: Specs & Trap Masking
        gsm, micron, gsm_flag, mic_flag, spec_flags = _extract_specs_and_mask_traps(doc)
        has_ply = "has_ply" in spec_flags

        # Tier 1 + Tier 2: Category
        category, cat_state, _ = _extract_category(doc, has_ply=has_ply)

        # Tier 1 + Tier 2: Quantity & Unit
        quantity, unit, qty_state, _ = _extract_quantity_and_unit(doc, category=category)

        # Tier 1 + Tier 2: Location
        location, loc_state = _extract_location(doc)

        # Cross-Field Sanity Gate (tightened to avoid false escalations)
        flagged_fields: list[str] = []
        field_states: dict[str, str] = {
            "category": cat_state,
            "quantity": qty_state,
            "unit": qty_state,
            "gsm": "CONFLICT" if gsm_flag else "CLEAN",
            "micron": "CONFLICT" if mic_flag else "CLEAN",
            "location": loc_state,
        }
        if cat_state in {"UNRESOLVED", "CONFLICT"}:
            flagged_fields.append("category")
        if qty_state in {"FLAGGED", "CONFLICT", "UNRESOLVED"}:
            if quantity is None or qty_state == "CONFLICT":
                flagged_fields.append("quantity")
                if unit is None:
                    flagged_fields.append("unit")
        if gsm_flag or (category == "film" and gsm is not None and gsm > 200):
            flagged_fields.append("gsm")
        if mic_flag or (category == "corrugated_box" and micron is not None and gsm is None):
            flagged_fields.append("micron")
        if loc_state == "FLAGGED" or (
            loc_state == "UNRESOLVED" and location is None and _has_plausible_loc_hint(doc)
        ):
            flagged_fields.append("location")

        result: dict[str, Any] = {
            "category": category,
            "quantity": quantity,
            "unit": unit,
            "gsm": gsm,
            "micron": micron,
            "location": location,
        }

        # Tier 3: Optional Local CPU GGUF Fallback (auto-on when model is present)
        if flagged_fields:
            result = _TIER3_FALLBACK.resolve_flagged(
                doc.raw, result, flagged_fields, field_states=field_states
            )

        return _validate_output(result)
    except Exception:
        return _validate_output({})
