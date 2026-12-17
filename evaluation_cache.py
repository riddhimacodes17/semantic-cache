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
    #  print(
    #  f"ID:{test_id} |"
    #  f"Query: {user_question} | "
    #  f"Expected: {expected_result} | "
    #  f"Actual: {actual_result} "
    #   )
TP=0
FP=0
TN=0
FN=0
cursor.execute("""
    SELECT expected_result, actual_result
    FROM benchmark_queries
""")
evaluated_results=cursor.fetchall()
conn.close()
for expected,actual in evaluated_results:
    if expected=="HIT" and actual=="HIT":
        TP+=1
    elif expected=="HIT" and actual=="MISS":
        FN+=1
    elif expected=="MISS" and actual=="HIT":
        FP+=1       
    elif expected=="MISS" and actual=="MISS":
        TN+=1
precision=(TP/(TP+FP))*100
recall=(TP/(TP+FN))*100
accuracy=((TP+TN)/(TP+TN+FP+FN))*100
f1_score=2*(precision*recall)/(precision+recall)
print(f"Precision: {precision}%")
print(f"Recall: {recall}%")
print(f"Accuracy: {accuracy}%")
print(f"F1 Score: {f1_score:.2f}%")