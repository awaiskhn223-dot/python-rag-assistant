import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

chat = client.chat.completions.create(
   model="openai/gpt-oss-20b",
    messages=[{"role": "user", "content": "Say hello, I am Python RAG Assistant"}]
)
print(chat.choices[0].message.content)
