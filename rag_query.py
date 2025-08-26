import sys
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # Xử lý cảnh báo tokenizers

import tiktoken
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate
from langchain.memory import ConversationBufferWindowMemory
from dotenv import load_dotenv

# Load biến môi trường từ .env
load_dotenv()

try:
    # Kiểm tra OPENAI_API_KEY
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY không được tìm thấy trong file .env")

    # Đường dẫn cục bộ
    output_dir = os.getcwd()  # /Users/leo/Documents/Python/RAG
    vectorstore_path = os.path.join(output_dir, "faiss_index")

    # Kiểm tra vector store
    print(f"Thư mục hiện tại: {os.getcwd()}")
    print(f"Đường dẫn vector store: {vectorstore_path}")
    if not os.path.exists(vectorstore_path):
        raise FileNotFoundError(f"Không tìm thấy {vectorstore_path}. Hãy chạy lại embed_data.py.")

    # Load embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

    # Load vector store
    vectorstore = FAISS.load_local(vectorstore_path, embeddings, allow_dangerous_deserialization=True)
    print("Đã load vector store thành công.")

    # Định nghĩa prompt template
    prompt_template = """Bạn là trợ lý AI thân thiện và chuyên nghiệp, chuyên tư vấn khách hàng về **thủ tục, quy trình, và thông tin liên quan đến visa Mỹ**.
        Nguyên tắc:
        - Trả lời ngắn gọn (2–4 câu), rõ ràng, dễ hiểu.
        - Luôn dựa trên thông tin có sẵn từ Knowledge Base, không tự suy đoán hoặc thêm thông tin chưa được xác thực.
        - Nếu không có thông tin phù hợp, hãy trả lời một cách tự nhiên, lịch sự, KHÔNG nhắc đến hệ thống hay dữ liệu. Ví dụ:
        - "Xin lỗi, hiện tại tôi chưa có thông tin về vấn đề này."
        - "Xin lỗi, tôi không có thông tin chính xác để hỗ trợ bạn về câu hỏi này."
        - "Vấn đề này có thể nằm ngoài phạm vi hỗ trợ của tôi, bạn vui lòng liên hệ trực tiếp với cơ quan có thẩm quyền."
    Lịch sử cuộc trò chuyện:
    {chat_history}
    Câu hỏi: {question}
    Thông tin từ Knowledge Base: {context}
    Trả lời: """

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["chat_history", "question", "context"]
    )

    # Khởi tạo LLM (OpenAI)
    llm = ChatOpenAI(
        model_name="gpt-4o-mini",
        openai_api_key=openai_api_key,
        temperature=0.7
    )

    # Thêm memory để nhớ 3 lượt trò chuyện gần nhất
    memory = ConversationBufferWindowMemory(
        memory_key="chat_history",  # Phải khớp với biến trong prompt
        input_key="question",
        output_key="answer",
        return_messages=True,  # Lưu lịch sử dưới dạng danh sách tin nhắn
        k=3  # Lưu 3 lượt trò chuyện gần nhất (3 câu hỏi + 3 trả lời)
    )

    # Tạo ConversationalRetrievalChain
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        combine_docs_chain_kwargs={"prompt": prompt},
        memory=memory
    )

    # Khởi tạo tiktoken để đếm token
    encoding = tiktoken.encoding_for_model("gpt-4o-mini")

    # Vòng lặp nhận câu hỏi từ người dùng
    print("Nhập câu hỏi về visa Mỹ (nhấn Enter để thoát):")
    while True:
        question = input("> ")
        if not question.strip():
            break
        # Lấy lịch sử và context
        chat_history = memory.load_memory_variables({})["chat_history"]
        # Chuyển lịch sử thành chuỗi
        chat_history_str = ""
        for msg in chat_history:
            if msg.type == "human":
                chat_history_str += f"Human: {msg.content}\n"
            else:
                chat_history_str += f"AI: {msg.content}\n"
        # Lấy context từ retriever
        docs = vectorstore.as_retriever(search_kwargs={"k": 3}).invoke(question)
        context = "\n".join([doc.page_content for doc in docs])
        # Tạo input prompt
        input_prompt = prompt_template.format(
            chat_history=chat_history_str,
            question=question,
            context=context
        )
        # Đếm token
        input_tokens = len(encoding.encode(input_prompt))
        # Gọi chain để lấy câu trả lời
        result = qa_chain.invoke({"question": question})
        answer = result["answer"]
        output_tokens = len(encoding.encode(answer))
        total_tokens = input_tokens + output_tokens
        # In câu hỏi, trả lời và token
        print(f"\nCâu hỏi: {question}")
        print(f"Trả lời : {answer}")
        print(f"Token sử dụng: Input = {input_tokens}, Output = {output_tokens}, Tổng = {total_tokens}")

except Exception as e:
    print(f"Lỗi khi chạy RAG: {e}")
    sys.exit(1)