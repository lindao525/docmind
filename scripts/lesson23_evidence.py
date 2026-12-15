"""Lesson 23 evidence delegates stable row hashing, with an isolated destination."""

from hashlib import sha256

from scripts import lesson22_evidence as evidence

ROOT = evidence.ROOT
evidence.DIRECTORY = ROOT / "data/lesson23"


def histories():
    paths = []
    for number in (12, 15, 16, 17, 18, 19, 20, 21, 22):
        paths.extend((ROOT / f"data/lesson{number}").rglob("*"))
        paths.extend((ROOT / "data").glob(f"lesson{number}-*.json"))
        paths.extend((ROOT / "data").glob(f"lesson{number}-*.md"))
    return {
        path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in sorted(set(paths))
        if path.is_file() and not path.name.startswith("app-runtime")
    }


evidence.histories = histories


if __name__ == "__main__":
    evidence.main()
