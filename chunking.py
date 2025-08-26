import sys
import os
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.schema import Document
import pickle
from dotenv import load_dotenv

# Load biến môi trường từ file .env
load_dotenv()

try:
    # Sử dụng thư mục hiện tại
    output_dir = os.getcwd()  # Lấy thư mục hiện tại (/Users/leo/Documents/Python/RAG)
    text_file_path = os.path.join(output_dir, "visa_knowledge_base.txt")
    pickle_file_path = os.path.join(output_dir, "texts.pkl")
    input_file_path = os.path.join(output_dir, "visa_data.txt")

    # Kiểm tra thư mục hiện tại và đường dẫn
    print(f"Thư mục hiện tại: {os.getcwd()}")
    print(f"Đường dẫn visa_data.txt: {input_file_path}")

    # Đọc dữ liệu từ visa_data.txt
    if not os.path.exists(input_file_path):
        raise FileNotFoundError(f"Không tìm thấy {input_file_path}. Vui lòng tạo file với nội dung visa.")
    with open(input_file_path, "r", encoding="utf-8") as f:
        data = f.read()
    if not data.strip():
        raise ValueError(f"File {input_file_path} rỗng. Vui lòng thêm nội dung visa.")

    # Lưu dữ liệu vào visa_knowledge_base.txt
    with open(text_file_path, "w", encoding="utf-8") as file:
        file.write(data)
    print(f"Đã lưu tài liệu visa vào {text_file_path}")

    # Kiểm tra file visa_knowledge_base.txt
    if not os.path.exists(text_file_path):
        raise FileNotFoundError(f"Không thể tạo {text_file_path}. Kiểm tra quyền ghi thư mục.")
    if os.path.getsize(text_file_path) == 0:
        raise ValueError(f"File {text_file_path} rỗng. Kiểm tra dữ liệu đầu vào.")

    # Load dữ liệu và split thành chunks
    loader = TextLoader(text_file_path, encoding="utf-8")
    documents = loader.load()
    if not documents:
        raise ValueError(f"Không load được tài liệu từ {text_file_path}. File có thể rỗng hoặc lỗi định dạng.")

    text_splitter = CharacterTextSplitter(chunk_size=700, chunk_overlap=150)
    texts = text_splitter.split_documents(documents)
    print(f"Đã xử lý {len(texts)} đoạn văn bản.")
    if len(texts) == 0:
        raise ValueError("Danh sách texts rỗng, kiểm tra dữ liệu đầu vào.")

    # Lưu texts vào pickle
    with open(pickle_file_path, "wb") as f:
        pickle.dump(texts, f)
    print(f"Đã lưu texts vào {pickle_file_path} để kiểm tra.")

    print("Đã xử lý dữ liệu thành công.")
except Exception as e:
    print(f"Lỗi khi xử lý dữ liệu: {e}")
    sys.exit(1)