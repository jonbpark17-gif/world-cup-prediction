import json
from pathlib import Path
from typing import Any

import requests

API_KEY = "83vvgKhpO7bffeEfVcMMjueAh0pWPiQWAQirAaem"
URL = "https://api.sportradar.com/soccer-extended/trial/v4/en/competitions.json"
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "tournament_ids.json"
KEYWORDS = [
    "world cup",
    "copa america",
    "euro",
    "gold cup",
    "afcon",
    "asian qualifiers",
    "conmebol",
    "uefa",
]

TARGET_TOURNAMENTS = {
    "FIFA World Cup",
    "FIFA World Cup Qualification",
    "UEFA Euro",
    "UEFA Euro Qualification",
    "CONMEBOL Copa America",
    "CONCACAF Gold Cup",
    "Africa Cup of Nations",
    "AFC Asian Qualifiers",
}

EXCLUDED_TOKENS = (
    "women",
    "u17",
    "u18",
    "u19",
    "u20",
    "u21",
    "youth",
    "club",
    "champions league",
    "europa league",
    "conference league",
    "super cup",
    "youth league",
    "nations league",
    "libertadores",
    "sudamericana",
    "recopa",
    "olympic",
    "qualifying",
)


def extract_competitions(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        for key in ("competitions", "results", "items"):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        return []
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    return []


def filter_tournament_ids(payload: Any) -> dict[str, str]:
    filtered: dict[str, str] = {}
    for competition in extract_competitions(payload):
        name = str(competition.get("name", "")).strip()
        if not name:
            continue
        lowered = name.lower()
        if any(token in lowered for token in EXCLUDED_TOKENS):
            continue
        if any(keyword.lower() in lowered for keyword in KEYWORDS):
            if name in TARGET_TOURNAMENTS or any(
                target.lower() in lowered for target in TARGET_TOURNAMENTS
            ):
                competition_id = competition.get("id") or competition.get("competition_id") or competition.get("competitionId")
                if competition_id:
                    filtered[name] = str(competition_id)
    return dict(sorted(filtered.items(), key=lambda item: item[0].lower()))


def fetch_competitions() -> dict[str, str]:
    response = requests.get(URL, headers={"x-api-key": API_KEY}, timeout=60)
    response.raise_for_status()
    return filter_tournament_ids(response.json())


def main() -> None:
    mapping = fetch_competitions()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(mapping, handle, indent=2)
    print(json.dumps(mapping, indent=2))
    print(f"\nSaved {len(mapping)} tournament IDs to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
