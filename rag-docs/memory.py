from pathlib import Path

MEMORY_PATH = Path(__file__).parent / "user_memory.txt"


def load_memory() -> str:
    if not MEMORY_PATH.exists():
        return ""
    return MEMORY_PATH.read_text(encoding="utf-8").strip()


def save_memory(fact: str) -> None:
    fact = fact.strip()
    if not fact:
        return
    existing = load_memory()
    lines = existing.splitlines() if existing else []
    if fact not in lines:
        lines.append(fact)
        MEMORY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")