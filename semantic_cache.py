import sqlite3
import numpy as np
import time
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim
import os
from dotenv import load_dotenv
from groq import Groq
load_dotenv()
client=Groq(
     api_key=os.environ.get("GROQ_API_KEY")
)
model=SentenceTransformer("all-MiniLM-L6-v2")

#DB INITIALIZATION
conn = sqlite3.connect("semantic_cache.db")
cursor = conn.cursor()

cursor.execute("""
    CREATE TABLE IF NOT EXISTS cache_entries (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        question TEXT NOT NULL,
        answer TEXT NOT NULL,
        embedding BLOB NOT NULL
    )
""")
conn.commit()

#DB FUNCTIONS
def insert_cache(question, answer, embedding):
     embedding_blob = embedding.astype(np.float32).tobytes()
     cursor.execute("""
     INSERT INTO cache_entries (question, answer, embedding)
     VALUES (?, ?, ?)
     """, (question, answer, embedding_blob))
     conn.commit()
def fetch_cache():
     cursor.execute("SELECT question, answer, embedding FROM cache_entries")
     rows = cursor.fetchall()
     cache_entries = []
     for question, answer, embedding_blob in rows:
         embedding = np.frombuffer(embedding_blob, dtype=np.float32)
         cache_entries.append({
            "question":question, 
            "answer":answer, 
            "embedding":embedding
         })
     return cache_entries

def callLLM(question):
     response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role":"system","content": "You are a helpful assistant. Answer the question in not more than one line."},
            {"role": "user", "content": f"Question: {question}"}
        ]
     )
     ai_response=response.choices[0].message.content
     insert_cache(question, ai_response, model.encode(question))
     return ai_response
cache_hits=0
cache_misses=0
hit_latencies=[]
miss_latencies=[]
while True:
     best_similarity=0
     question=input("Enter your question:")
     if question.lower()=="exit":
         break
     query_start=time.perf_counter()
     question_embedding=model.encode(question)
     stored_entries=fetch_cache()
     for entries in stored_entries:
         cached_question=entries["question"]
         cached_answer=entries["answer"]
         cached_embedding=entries["embedding"]
         similarity=cos_sim(question_embedding,cached_embedding)
         if similarity.item()>best_similarity:
             best_similarity=similarity.item()
             relevant_answer=cached_answer
             relevant_question=cached_question
     if best_similarity>0.65:
         cache_hits=cache_hits+1
         print("Found similar question in cache:",relevant_question)
         print("Answer from cache:",relevant_answer)
     else:
         cache_misses=cache_misses+1
         print("No relevant answer found in cache,calling llm...")
         ai_response=callLLM(question)
         print("\nAI:",ai_response)
         insert_cache(question, ai_response, question_embedding)
     query_latency=time.perf_counter()-query_start
     if best_similarity>0.6:
         hit_latencies.append(query_latency)
     else:
         miss_latencies.append(query_latency)

#HIT/MISS LATENCIES=> time taken to retrieve answer from cache or from llm
print("----PERFORMANCE SUMMARY----")
if hit_latencies:
     avg_hit_latency=sum(hit_latencies)/len(hit_latencies)
     print(f"Average Cache Hit Latency: {avg_hit_latency:.4f} seconds")
else:
     print("No cache hits yet.")
if miss_latencies:
     avg_miss_latency=sum(miss_latencies)/len(miss_latencies)
     print(f"Average Cache Miss Latency: {avg_miss_latency:.4f} seconds")
else:
     print("No cache misses yet.")

#CACHE HIT RATE
total_queries=cache_hits+cache_misses
if total_queries>0:
     print(f"Total Queries: {total_queries}")
     print(f"Cache Hits: {cache_hits}")
     hit_rate=(cache_hits/total_queries) * 100
     print(f"Cache Hit Rate: {hit_rate:.2f}%")
else:
     print("No queries yet.")

#LATENCY IMPROVEMENT PERCENTAGE
if hit_latencies and miss_latencies:
     latency_improvement=((avg_miss_latency-avg_hit_latency)/avg_miss_latency)*100
     print(f"Latency Improvement: {latency_improvement:.2f}%")
else:
     print("Not enough data to calculate latency improvement.")