"""
Canonical national-team names — shared across stages.

StatsBomb and Sportradar spell some nations differently. To give each nation a
single linked history (form, Elo, strength) across both sources, every team name
is mapped through canonical_team() before aggregation.

Only names that genuinely differ are listed. Pairs the user expected but that
DON'T both exist in the current data:
  - Côte d'Ivoire : StatsBomb only (correctly stored as U+00F4 'ô'); Sportradar's
                    CAF qualifier feed doesn't carry it — no link to make.
  - Cape Verde    : StatsBomb only ("Cape Verde Islands"); renamed for cleanliness
                    and future Sportradar CAF coverage, but no SR counterpart yet.
  - USA           : Sportradar carries neither "USA" nor "United States" (host,
                    auto-qualified) — nothing to link.

Canonical name chosen on the left; every known spelling maps to it.
"""

# raw spelling (either source)  ->  canonical name
ALIASES = {
    # --- real cross-source links (same nation in BOTH sources) ---
    "Czech Republic": "Czechia",      # SB "Czech Republic" / SR "Czechia"
    "IR Iran": "Iran",                # SB "Iran"           / SR "IR Iran"
    "Korea Republic": "South Korea",  # SB "South Korea"    / SR "Korea Republic"
    "Turkey": "Türkiye",              # SB "Turkey"         / SR "Turkiye"
    "Turkiye": "Türkiye",
    # --- StatsBomb-only cleanups (no SR counterpart yet) ---
    "Cape Verde Islands": "Cape Verde",
    # --- FIFA-ranking spellings -> our canonical names (Stage 5 prior) ---
    "USA": "United States",
    "Cabo Verde": "Cape Verde",
    "Republic of Ireland": "Ireland",
    "Kyrgyz Republic": "Kyrgyzstan",
    "Hong Kong China": "Hong Kong",
    "The Gambia": "Gambia",
}


def canonical_team(name):
    """Map any known spelling to its canonical national-team name."""
    if name is None:
        return name
    return ALIASES.get(name.strip(), name.strip())
