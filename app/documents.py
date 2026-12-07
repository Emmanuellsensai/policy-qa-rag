"""Load the policy files and split each one into its numbered sections (one chunk per section)."""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    doc_id: str     # file name without .md, e.g. "04_business_travel_policy"
    doc_title: str  # e.g. "Business Travel Policy"
    section: str    # e.g. "4"
    heading: str    # e.g. "Accommodation"
    text: str

    @property
    def key(self) -> str:
        return f"{self.doc_id}#{self.section}"


def load_chunks(policy_dir: Path) -> list[Chunk]:
    chunks = []
    for path in sorted(Path(policy_dir).glob("*.md")):
        chunks.extend(split_into_sections(path))
    if not chunks:
        raise RuntimeError(f"No policy sections found in {policy_dir}")
    return chunks


def split_into_sections(path: Path) -> list[Chunk]:
    """Turn "# Title" and "## N. Heading" lines into one Chunk per section."""
    doc_id = path.stem
    doc_title = doc_id
    chunks = []
    section, heading, lines = None, "", []

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            doc_title = line[2:].strip()
        elif line.startswith("## "):
            if section is not None:
                chunks.append(Chunk(doc_id, doc_title, section, heading, "\n".join(lines).strip()))
            number, _, heading = line[3:].partition(".")
            section, heading, lines = number.strip(), heading.strip(), []
        elif section is not None:
            lines.append(line)

    if section is not None:
        chunks.append(Chunk(doc_id, doc_title, section, heading, "\n".join(lines).strip()))
    return chunks


def normalise(text: str) -> str:
    """Compare text the way the graders do: ignore Markdown symbols and extra spaces, keep case."""
    for symbol in ["*", "#", "`", ">", "-"]:
        text = text.replace(symbol, "")
    text = text.replace("’", "'")
    return " ".join(text.split())
