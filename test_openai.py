# test_openai.py
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")
llm = ChatOpenAI(model_name="gpt-4o-mini", openai_api_key=openai_api_key)
print("Khởi tạo ChatOpenAI thành công.")