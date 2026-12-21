"""Load the program cards in data/program_cards/.

Cards are drafts until a person checks every citation against the PDF and sets
review_status to "verified" (tests/test_program_cards.py checks the quotes automatically).
"""

from functools import lru_cache
from pathlib import Path

from src.schemas.programs import ProgramCard

REPO_ROOT = Path(__file__).resolve().parents[2]
CARDS_DIR = REPO_ROOT / "data" / "program_cards"


@lru_cache(maxsize=1)
def load_cards(directory: Path = CARDS_DIR) -> dict[str, ProgramCard]:
    """All cards keyed by program_id. The file name must be '<program_id>.json'."""
    cards = {}
    for path in sorted(directory.glob("*.json")):
        card = ProgramCard.model_validate_json(path.read_text(encoding="utf-8"))
        if path.stem != card.program_id:
            raise ValueError(f"{path.name}: file name does not match program_id {card.program_id!r}")
        cards[card.program_id] = card
    return cards


def get_card(program_id: str) -> ProgramCard:
    cards = load_cards()
    if program_id not in cards:
        raise KeyError(f"no program card for {program_id!r}; known: {sorted(cards)}")
    return cards[program_id]
