import json
from pathlib import Path
from pydantic import BaseModel, Field

TEST_FILE = Path(__file__).parent / "tests.jsonl"

class Test_Question(BaseModel):
    """A test question with expected keywords and reference answer."""
    question: str = Field(description="The question to ask RAG system")
    keywords: list[str] = Field(description="The keywords that must appear in the retrieved context")
    reference_answer: str = Field(description="The reference answer to the question")
    category: str = Field(description="Question category: direct_fact,spanning, temporal")

def load_tests() -> list[Test_Question]:
    tests = []
    with open(TEST_FILE, "r", encoding="utf-8") as file:
        for line in file:
            data = json.loads(line.strip())
            tests.append(Test_Question(**data))
    return tests

