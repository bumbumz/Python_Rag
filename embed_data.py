import sys
import os
import pickle
from langchain.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

# Load biến môi trường từ file .env
load_dotenv()

try:
    # Đường dẫn cục bộ
    pickle_file_path = os.path.join(os.getcwd(), "texts.pkl")  # /Users/leo/Documents/Python/RAG/texts.pkl

    # Kiểm tra đường dẫn
    print(f"Thư mục hiện tại: {os.getcwd()}")
    print(f"Đường dẫn texts.pkl: {pickle_file_path}")

    # Load texts từ file pickle
    if 'texts' not in globals():
        print("Biến texts không tồn tại, thử load từ file...")
        try:
            with open(pickle_file_path, "rb") as f:
                texts = pickle.load(f)
            print(f"Đã load {len(texts)} đoạn văn bản từ {pickle_file_path}")
        except FileNotFoundError:
            print(f"Không tìm thấy file {pickle_file_path}, hãy chạy lại chunking.py.")
            sys.exit(1)

    if not texts or len(texts) == 0:
        raise ValueError("Danh sách texts rỗng, hãy chạy lại chunking.py.")

    # Tạo embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
    vectorstore = FAISS.from_documents(texts, embeddings)
    print("Đã tạo vector store thành công.")

    # Lưu vector store
    vectorstore.save_local(os.path.join(os.getcwd(), "faiss_index"))
    print(f"Đã lưu vector store vào {os.path.join(os.getcwd(), 'faiss_index')}")
except Exception as e:
    print(f"Lỗi khi tạo vector store: {e}")
    sys.exit(1)