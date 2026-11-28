"""Map Common Voice free-text `accents` labels to regions.

Terminology: the `variant` column gives the national *variety* (pt-PT / pt-BR). The
`accents` column describes the *regional accent* inside that variety, e.g. Porto vs
Lisbon, or North-East vs South Brazil. This answers the teacher's question about
under-represented regions in both countries.

The `accents` field is self-reported free text, so this mapping is a documented
*research decision*: put the final version in the report appendix.

How it works
------------
1. Text is lowercased and diacritics are removed ('São Paulo' -> 'sao paulo').
2. Keywords are matched as whole words, **longest keyword first**, so
   'rio grande do sul' wins over 'sul' and 'mato grosso do sul' wins over 'sul'.
3. Region keywords depend on the variant: 'norte' means Brazil's North for
   pt-BR speakers and Portugal's North for pt-PT speakers.
4. If one label matches two different regions, the result is 'mixed'.
5. MANUAL_OVERRIDES (exact raw label -> region) wins over everything. Fill it
   after looking at `results/audit_accents_unmapped.csv`.
"""
from __future__ import annotations

import re

from cv_utils import PT_BR, PT_PT, strip_accents

# Countries other than Brazil/Portugal: independent of the variant.
OTHER_COUNTRIES = {
    "Other PT-speaking country": [
        "angola", "angolano", "mocambique", "mocambicano", "cabo verde",
        "cabo-verdiano", "guine", "guine-bissau", "sao tome", "timor", "macau",
        "africano", "africa",
    ],
}

REGIONS = {
    PT_BR: {
        "BR-North": [
            "norte", "nortista", "north", "northern", "amazonas", "amazonense", "manaus",
            "manauara", "paraense",
            "belem", "acre", "acreano", "rondonia", "roraima", "amapa", "tocantins",
        ],
        "BR-North-East": [
            "nordeste", "nordestino", "nordestina", "nordest", "northeast", "north-east",
            "seridoense", "bahia", "baiano", "baiana",
            "salvador", "pernambuco", "pernambucano", "recife", "ceara", "cearense",
            "fortaleza", "maranhao", "maranhense", "piaui", "piauiense", "paraiba",
            "paraibano", "joao pessoa", "rio grande do norte", "potiguar", "natal",
            "alagoas", "alagoano", "maceio", "sergipe", "sergipano", "aracaju",
        ],
        "BR-Centre-West": [
            "centro-oeste", "centro oeste", "goias", "goiano", "goiania", "brasilia",
            "brasiliense", "distrito federal", "mato grosso", "mato grosso do sul",
            "cuiaba", "campo grande",
        ],
        "BR-South-East": [
            "sudeste", "sao paulo", "paulista", "paulistano", "paulistana",
            "rio de janeiro", "carioca", "fluminense", "minas gerais", "minas",
            "mineiro", "mineira", "belo horizonte", "espirito santo", "capixaba",
            "caipira", "ribeirao preto", "rj", "sp",
        ],
        "BR-South": [
            "sul", "sulista", "south", "southern", "gaucho", "gaucha", "rio grande do sul",
            "porto alegre", "rmpoa", "parana", "paranaense", "curitiba", "curitibano",
            "santa catarina", "catarinense", "florianopolis", "manezinho", "tubarao",
            "tubaronense",
        ],
    },
    PT_PT: {
        "PT-North": [
            "norte", "nortenho", "nortenha", "north", "northern", "porto", "portuense",
            "tripeiro", "matosinhos", "duriense",
            "minho", "minhoto", "braga", "bracarense", "tras-os-montes",
            "transmontano", "viana do castelo", "guimaraes", "douro", "vila real",
            "braganca",
        ],
        "PT-Centre": [
            "centro", "coimbra", "beira", "beirao", "beira alta", "beira baixa",
            "beira litoral", "aveiro", "viseu", "leiria", "castelo branco", "guarda",
        ],
        "PT-Lisbon": ["lisboa", "lisboeta", "alfacinha", "setubal", "grande lisboa"],
        "PT-South": [
            "sul", "south", "southern", "alentejo", "alentejano", "alentejana", "algarve", "algarvio",
            "algarvia", "faro", "evora", "beja",
        ],
        "PT-Islands": [
            "acores", "acoriano", "acoriana", "madeira", "madeirense", "ilhas",
            "funchal", "ponta delgada",
        ],
    },
}

# Exact raw label (as written in the TSV) -> region. Fill after the first audit.
MANUAL_OVERRIDES: dict[str, str] = {
    # Decided after the first audit of release 27.0 (2026-11-26):
    "Zona limítrofe com a Galiza": "PT-North",          # border with Galicia = Minho
    # Kept unmapped on purpose (no region named, or the speaker says the accent is weak):
    # "neutro", "Brasileiro", "Português do Brasil", "Nativo", "LIMPO", "Padrão", "Interiorano",
    # a long free-text label saying the parents are from the North-East but the accent is weak,
    # "Noroeste" (ambiguous), "galego" (Galician, not a Portuguese region), "nativo de inglês".
}

MIXED = "mixed"
UNMAPPED = "unmapped"
NO_LABEL = "no label"


def _compile(keyword_table: dict[str, list[str]]):
    pairs = [(kw, region) for region, kws in keyword_table.items() for kw in kws]
    pairs.sort(key=lambda p: len(p[0]), reverse=True)  # longest first
    return [(re.compile(rf"(?<![\w-]){re.escape(kw)}(?![\w-])"), kw, region)
            for kw, region in pairs]


_PATTERNS = {v: _compile({**OTHER_COUNTRIES, **tbl}) for v, tbl in REGIONS.items()}


def map_accent(label: str, variant: str) -> str:
    """Return the region for one raw accent label, given the speaker's variant."""
    label = str(label).strip()
    if not label:
        return NO_LABEL
    if label in MANUAL_OVERRIDES:
        return MANUAL_OVERRIDES[label]
    patterns = _PATTERNS.get(variant)
    if patterns is None:  # variant unknown: only other countries can be matched
        patterns = _compile(OTHER_COUNTRIES)
    text = strip_accents(label)
    found = set()
    for pattern, _kw, region in patterns:
        if pattern.search(text):
            found.add(region)
            text = pattern.sub(" ", text)  # consume, so 'sul' inside 'rio grande do sul' is not re-counted
    if not found:
        return UNMAPPED
    return found.pop() if len(found) == 1 else MIXED


def map_accent_cell(cell: str, variant: str) -> str:
    """One TSV cell may hold several labels separated by '|'. Combine their regions."""
    parts = [p.strip() for p in str(cell).split("|") if p.strip()]
    if not parts:
        return NO_LABEL
    regions = {map_accent(p, variant) for p in parts}
    known = regions - {UNMAPPED}
    if not known:
        return UNMAPPED
    if MIXED in known or len(known) > 1:
        return MIXED
    return known.pop()
