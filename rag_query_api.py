import os
import tiktoken
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate
from langchain.memory import ConversationBufferWindowMemory
from dotenv import load_dotenv

# Tắt parallelism để tránh lỗi tokenizers
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Khởi tạo FastAPI
app = FastAPI(title="Visa US Query API")

# Định nghĩa request body
class QueryRequest(BaseModel):
    question: str

# Định nghĩa response body
class QueryResponse(BaseModel):
    answer: str
    tokens: dict

# Load biến môi trường từ .env
load_dotenv()

# Khởi tạo các thành phần toàn cục
try:
    # Kiểm tra OPENAI_API_KEY
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY không được tìm thấy trong file .env")

    # Đường dẫn cục bộ
    output_dir = os.getcwd()  # /Users/leo/Documents/Python/RAG
    vectorstore_path = os.path.join(output_dir, "faiss_index")

    # Kiểm tra vector store
    if not os.path.exists(vectorstore_path):
        raise FileNotFoundError(f"Không tìm thấy {vectorstore_path}. Hãy chạy lại embed_data.py.")

    # Load embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

    # Load vector store
    vectorstore = FAISS.load_local(vectorstore_path, embeddings, allow_dangerous_deserialization=True)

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
        memory_key="chat_history",
        input_key="question",
        output_key="answer",
        return_messages=True,
        k=3  # Lưu 3 lượt trò chuyện gần nhất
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

except Exception as e:
    print(f"Lỗi khi khởi tạo API: {e}")
    raise

@app.post("/query", response_model=QueryResponse)
async def query_rag(request: QueryRequest):
    try:
        question = request.question
        if not question.strip():
            raise HTTPException(status_code=400, detail="Câu hỏi không được để trống")

        # Lấy lịch sử và context
        chat_history = memory.load_memory_variables({})["chat_history"]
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

        # Đếm input tokens
        input_tokens = len(encoding.encode(input_prompt))

        # Gọi chain để lấy câu trả lời
        result = qa_chain.invoke({"question": question})
        answer = result["answer"]

        # Đếm output tokens
        output_tokens = len(encoding.encode(answer))
        total_tokens = input_tokens + output_tokens

        # Trả về response
        return QueryResponse(
            answer=answer,
            tokens={
                "input": input_tokens,
                "output": output_tokens,
                "total": total_tokens
            }
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi khi xử lý câu hỏi: {str(e)}")
