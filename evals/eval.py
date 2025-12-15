import os
import sys
from pathlib import Path
import math
from dotenv import load_dotenv
from test import load_tests
from pydantic import BaseModel, Field
from test import Test_Question, load_tests
from litellm import completion

# Add parent directory to path to import from rag_answer
sys.path.insert(0, str(Path(__file__).parent.parent))
from rag_answer import fetch_context, answer_question

load_dotenv()

model_name = "gpt-5-nano"
db_name = "chroma_db"
openai_api_key = os.getenv("OPENAI_API_KEY")

# Retrieval Evaluator
class RetrievalEvaluator(BaseModel):
    """Evaluation matrix for RAG system."""
    mrr: float = Field(description="Mean Reciprocal Rank - average across all keywords")
    ndcg: float = Field(description="Normalized Discounted Cumulative Gain(binary relevance scores)")
    keywords_found: int = Field(description="Keyword count found in top k retrieved contexts")
    total_keywords: int = Field(description="Total number of keywords to find")
    keyword_coverage: float = Field(description="Keyword coverage - percentage of keywords found")

# Answer Evaluator
class AnswerEvaluator(BaseModel):
    """LLM-as-a-judge evaluation matrix for answer correctness."""
    feedback: str = Field(description="Concise feedback on the answer quality, comparing it to the reference answer and evaluating based on the retrieved context")
    accuracy: float = Field(description="How factually correct is the answer compared to the reference answer? 1 (wrong. any wrong answer must score 1) to 5 (ideal - perfectly accurate). An acceptable answer would score 3.")
    completeness: float = Field(description="How complete is the answer in addressing all aspects of the question? 1 (very poor - missing key information) to 5 (ideal - all the information from the reference answer is provided completely). Only answer 5 if ALL information from the reference answer is included.")
    relevance: float = Field(description="How relevant is the answer to the specific question asked? 1 (very poor - off-topic) to 5 (ideal - directly addresses question and gives no additional information). Only answer 5 if the answer is completely relevant to the question and gives no additional information.")

# Calculate MRR - Mean Reciprocal Rank
def calcualte_mrr(keyword: str, retrieved_docs: list) -> float:
    """Calculate the Mean Reciprocal Rank for a given keyword."""
    keyword_lower = keyword.lower()
    for rank, doc in enumerate(retrieved_docs, start=1):
        if keyword_lower in doc.page_content.lower():
            return 1.0 / rank
    return 0.0

# Calculate DCG - Discounted Cumulative Gain
def calculate_dcg(relevances: list[int], k: int) -> float:
    """Calculate the Discounted Cumulative Gain for a given list of retrieved documents."""
    dcg = 0.0
    for i in range(min(k, len(relevances))):
        dcg += relevances[i] / math.log2(i + 2)
    return dcg

# Calculate NDCG - Normalized Discounted Cumulative Gain
def calculate_ndcg(keyword: str, retrieved_docs: list, k: int) -> float:
    """Calculate the Normalized Discounted Cumulative Gain for a given list of retrieved documents."""

    keyword_lower = keyword.lower()

    relevances = [1 if keyword_lower in doc.page_content.lower() else 0 for doc in retrieved_docs[:k]]

    dcg = calculate_dcg(relevances, k)

    ideal_relevances = sorted(relevances, reverse=True)
    idcg = calculate_dcg(ideal_relevances, k)
    return dcg / idcg if idcg > 0 else 0.0

# Evaluate Retrieval System with all parameters
def evaluate_retrieval(test: Test_Question, k: int = 10) -> RetrievalEvaluator:
    """Evaluate the retrieval system for a given test question and retrieved documents."""
    # print(f"Evaluating test: {test.question}")
    retrieved_docs = fetch_context(test.question)
    # Calculate MRR-Mean Reciprocal Rank
    mrr_score = [calcualte_mrr(keyword, retrieved_docs) for keyword in test.keywords]
    avg_mrr = sum(mrr_score) / len(mrr_score) if mrr_score else 0.0

    # Calculate NDCG-Normalized Discounted Cumulative Gain
    ndcg_score = [calculate_ndcg(keyword, retrieved_docs, k) for keyword in test.keywords]
    avg_ndcg = sum(ndcg_score) / len(ndcg_score) if ndcg_score else 0.0

    keywords_found = sum(1 for score in mrr_score if score > 0)
    total_keywords = len(test.keywords)
    keyword_coverage = (keywords_found / total_keywords * 100) if total_keywords > 0 else 0.0

    return RetrievalEvaluator(
        mrr=avg_mrr,
        ndcg=avg_ndcg,
        keywords_found=keywords_found,
        total_keywords=total_keywords,
        keyword_coverage=keyword_coverage
    )

# Evaluate All Tests Retrieval System 
def evaluate_retrieval_system():
    """Evaluate the retrieval system using batch async evaluation."""
    tests = load_tests()
    total_tests = len(tests)
    print(f"Total tests: {len(tests)}")
    # return evaluate_retrieval(tests[0])
    for index, test in enumerate(tests):
        print(f"\n\nEvaluating test {index}/{total_tests}: {test.question}")
        evaluator = evaluate_retrieval(test)
        progress = (index + 1) / total_tests
        yield test, evaluator, progress
    

def evaluate_question(test_num: int):
    tests = load_tests()
    test = tests[test_num]
    print(f"Evaluating test {test_num}: {test.question}")
    evaluator = evaluate_retrieval(test)
    return evaluator, test

# Evaluate Answer System
def get_answer(test: Test_Question):
    tests = load_tests()
    answer = answer_question(test.question)
    # print(f"Answer: {answer}")
    return answer

def evaluate_answer(answer: str, test: Test_Question):
    answer = get_answer(test)

    # LLM judge prompt
    judge_messages = [
        {
            "role": "system",
            "content": "You are an expert evaluator assessing the quality of answers. Evaluate the generated answer by comparing it to the reference answer. Only give 5/5 scores for perfect answers.",
        },
        {
            "role": "user",
            "content": f"""Question:
            {test.question}

            Generated Answer:
            {answer}

            Reference Answer:
            {test.reference_answer}

            Please evaluate the generated answer on three dimensions:
            1. Accuracy: How factually correct is it compared to the reference answer? Only give 5/5 scores for perfect answers.
            2. Completeness: How thoroughly does it address all aspects of the question, covering all the information from the reference answer?
            3. Relevance: How well does it directly answer the specific question asked, giving no additional information?

            Provide detailed feedback and scores from 1 (very poor) to 5 (ideal) for each dimension. If the answer is wrong, then the accuracy score must be 1.""",
        },
    ]

    judge_response = completion(model=model_name, messages=judge_messages, response_format=AnswerEvaluator)
    # print(f"Judge Response: {judge_response}")

    return judge_response.choices[0].message.content

def evaluate_all_answers():
    tests = load_tests()
    for test in tests:
        print(f"Evaluating test: {test.question}")
        answer = evaluate_answer(test)
        print(f"Answer: {answer}")
    return answer

# Test for all questions retrieval system
evaluator = evaluate_retrieval_system()
print(f"Evaluator: {evaluator}")
for test, evaluator, progress in evaluate_retrieval_system():
    print(f"Test: {test.question}")
    print(f"Evaluator: {evaluator}")
    print(f"Progress: {progress}")

# Test for single question retrieval system
# question_evaluator, question = evaluate_question(43)
# print(f"\nQuestion Evaluator: {question_evaluator}")

# #Getting question from the test and evaluating answer
# answer = get_answer(question)
# print(f"\nAnswer: {answer}")

# #Evaluating answer
# answer_evaluator = evaluate_answer(answer, question)
# print(f"\nAnswer Evaluator: {answer_evaluator}")



