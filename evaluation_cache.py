import sqlite3
import numpy as np
import time
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

model=SentenceTransformer("all-MiniLM-L6-v2")
THRESHOLD=0.65

#STORING TEST CASES FROM EVALUATION DB IN TUPLE
conn = sqlite3.connect("evaluation.db")
cursor = conn.cursor()
cursor.execute("""
    SELECT question, answer
    FROM seed_cache
""")
seed_entries = cursor.fetchall()
cursor.execute("""
    SELECT id, user_question, expected_result
    FROM benchmark_queries
""")
benchmark_queries = cursor.fetchall()

benchmark_cache=[]
for question in seed_entries:
     embedding=model.encode(question)
     benchmark_cache.append({
        "question":question,
        "embedding":embedding
     })
conn.close()
results=[]
for test_id,user_question, expected_result in benchmark_queries:
     user_embedding=model.encode(user_question)
     best_similarity=0
     relevant_question=None
     for entry in benchmark_cache:
         similarity=cos_sim([user_embedding], entry["embedding"])[0][0]
         if similarity.item()>best_similarity:
             best_similarity=similarity.item()
             relevant_question=entry["question"]
     if best_similarity>THRESHOLD:
         actual_result="HIT"
     else:
         actual_result="MISS"
     results.append((
           test_id,
           actual_result,
           best_similarity,
           relevant_question
         ))
     print(
     f"ID:{test_id} |"
     f"Query: {user_question} | "
     f"Expected: {expected_result} | "
     f"Actual: {actual_result} "
      )

conn = sqlite3.connect("evaluation.db")
cursor = conn.cursor()
for test_id, actual_result, similarity,matched_question in results:
     cursor.execute("""
        UPDATE benchmark_queries
        SET actual_result=?
        WHERE id=?
        """, (actual_result, test_id))
conn.commit()
print("saved results to benchmark_queries table")
conn.close()

        
    