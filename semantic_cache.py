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
cache=[]
def callLLM(question):
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role":"system","content": "You are a helpful assistant. Answer the question in not more than one line."},
            {"role": "user", "content": f"Question: {question}"}
        ]
    )
    ai_response=response.choices[0].message.content
    return ai_response
cache_hits=0
cache_misses=0
while True:
     best_similarity=0
     question=input("Enter your question:")
     if question.lower()=="exit":
         break
     question_embedding=model.encode(question)
     if not cache:
         cache_misses=cache_misses+1
         print("Cache is empty. Generating answer from model...")
         ai_response=callLLM(question)
         print("\nAI:",ai_response)
         cache.append((question, ai_response, question_embedding))
     else:
         for cached_question, cached_answer, cached_embedding in cache:
             similarity=cos_sim(question_embedding,cached_embedding)
             if similarity.item()>best_similarity:
                 best_similarity=similarity.item()
                 relevant_answer=cached_answer
                 relevant_question=cached_question
         if best_similarity>0.6:
             cache_hits=cache_hits+1
             print("Found similar question in cache:",relevant_question)
             print("Answer from cache:",relevant_answer)
         else:
             cache_misses=cache_misses+1
             print("No relevant answer found in cache,calling llm...")
             ai_response=callLLM(question)
             print("\nAI:",ai_response)
             cache.append((question, ai_response, question_embedding))