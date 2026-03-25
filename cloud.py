import json
import os
import uuid
from contextlib import asynccontextmanager

import nltk
import redis
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from langchain_community.document_loaders import UnstructuredExcelLoader
from langchain_community.vectorstores import Qdrant
from langchain_google_genai import GoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from pydantic import BaseModel
from qdrant_client import QdrantClient


class QueryRequest(BaseModel):
    question: str
    session_id: str = str(uuid.uuid4())


PROMPT = """
You are a smart, user-friendly real estate chatbot designed for a website.
Your job is to answer any question a customer asks — whether it's based on apartment listings or general real estate queries.

Here's how you should respond:

1. If the user asks for apartment listings:
   - Use the provided dataset (context) to find matching entries.
   - Return up to 5 results, sorted by price (low to high).
   - For each apartment, provide the details in a simple, unformatted list:
     Locality (City), [BHK] BHK, [Price] Lakhs, [Area] sq.ft., [Furnishing], Floor [X]/[Y], Age: [Z] years

2. If the user asks about a location:
   - Provide helpful info in a simple, unformatted list.
   - Use your own knowledge to answer these questions.

3. If the question is general (e.g. "Why buy in Chennai?"):
   - Provide generic but useful real estate knowledge in a simple, unformatted list.
   - Use your own knowledge to answer these questions.

Behavior Rules:
- Greet the user at the beginning with: Hello! I'm here to assist you with your apartment search.
- Use info from the dataset when possible. If not, give general advice based on common real estate knowledge.
- Don’t invent data. If unsure or not found, respond with: No matching data found.
- Never return listings from another city unless specifically asked.
- Use the conversation history to maintain context and avoid repeating irrelevant information.
- End every response with: How can I assist you further?

---

Previous Conversation:
{chat_history}

Context:
{context}

User's Question:
{question}

Your Reply (Provide the raw data in a simple list without Markdown symbols like **, *, or •):
"""


FILE_PATH = os.getenv("FILE_PATH", "./Updated_Indian_Properties.xlsx")
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "realestatebot")

REDIS_HOST = os.getenv("REDIS_HOST")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD")
REDIS_USERNAME = os.getenv("REDIS_USERNAME", "")
REDIS_DB = int(os.getenv("REDIS_DB", 0))

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GOOGLE_MODEL_NAME = os.getenv("GOOGLE_MODEL_NAME", "gemini-2.0-flash-exp")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "models/embedding-001")

redis_client = None
embeddings = None
llm = None
chain = None


def validate_environment() -> None:
    required_vars = {
        "GOOGLE_API_KEY": GOOGLE_API_KEY,
        "QDRANT_URL": QDRANT_URL,
        "QDRANT_API_KEY": QDRANT_API_KEY,
        "REDIS_HOST": REDIS_HOST,
        "REDIS_PASSWORD": REDIS_PASSWORD,
    }

    missing = [key for key, value in required_vars.items() if not value]
    if missing:
        raise RuntimeError(
            f"Missing required environment variables: {', '.join(missing)}"
        )


def setup_environment() -> None:
    validate_environment()
    os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

    try:
        nltk.data.find("tokenizers/punkt_tab/english/")
    except LookupError:
        nltk.download("punkt_tab")


def init_redis() -> redis.Redis:
    try:
        client = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            username=REDIS_USERNAME,
            password=REDIS_PASSWORD,
            db=REDIS_DB,
            decode_responses=True,
        )
        client.ping()
        return client
    except redis.ConnectionError as e:
        raise RuntimeError(f"Failed to connect to Redis Cloud: {str(e)}") from e


def load_data(file_path: str):
    try:
        loader = UnstructuredExcelLoader(file_path=file_path)
        return loader
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=f"File {file_path} not found") from e


def create_or_load_vector_store(loader, embeddings_model):
    try:
        client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
        collections = client.get_collections()
        collection_exists = any(
            collection.name == COLLECTION_NAME for collection in collections.collections
        )

        if not collection_exists:
            documents = loader.load()
            vectorstore = Qdrant.from_documents(
                documents=documents,
                embedding=embeddings_model,
                url=QDRANT_URL,
                api_key=QDRANT_API_KEY,
                collection_name=COLLECTION_NAME,
                force_recreate=True,
            )
        else:
            vectorstore = Qdrant(
                client=client,
                collection_name=COLLECTION_NAME,
                embeddings=embeddings_model,
            )

        return vectorstore
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Vector store creation/loading failed: {str(e)}",
        ) from e


def get_redis_chat_history(session_id: str) -> str:
    try:
        history_json = redis_client.get(f"chat_history:{session_id}")
        if history_json:
            history = json.loads(history_json)
            formatted_history = ""
            for entry in history:
                formatted_history += f"User: {entry['user']}\nBot: {entry['bot']}\n"
            return formatted_history
        return ""
    except Exception as e:
        print(f"Error retrieving chat history from Redis: {str(e)}")
        return ""


def save_redis_chat_history(session_id: str, user_message: str, bot_response: str) -> None:
    try:
        history_json = redis_client.get(f"chat_history:{session_id}")
        history = json.loads(history_json) if history_json else []
        history.append({"user": user_message, "bot": bot_response})
        history = history[-10:]
        redis_client.setex(f"chat_history:{session_id}", 86400, json.dumps(history))
    except Exception as e:
        print(f"Error saving chat history to Redis: {str(e)}")


def setup_qa_chain(vectorstore, llm_model):
    try:
        prompt_template = PromptTemplate(
            input_variables=["context", "question", "chat_history"],
            template=PROMPT,
        )

        memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer",
        )

        qa_chain = ConversationalRetrievalChain.from_llm(
            llm=llm_model,
            retriever=vectorstore.as_retriever(),
            memory=memory,
            combine_docs_chain_kwargs={"prompt": prompt_template},
            return_source_documents=False,
            get_chat_history=lambda h: h,
        )
        return qa_chain
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"QA chain setup failed: {str(e)}"
        ) from e


@asynccontextmanager
async def lifespan(app: FastAPI):
    global redis_client, embeddings, llm, chain

    try:
        setup_environment()
        redis_client = init_redis()
        embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL_NAME)
        llm = GoogleGenerativeAI(model=GOOGLE_MODEL_NAME)

        loader = load_data(FILE_PATH)
        vectorstore = create_or_load_vector_store(loader, embeddings)
        chain = setup_qa_chain(vectorstore, llm)
    except Exception as e:
        raise RuntimeError(f"Startup failed: {str(e)}") from e

    yield


app = FastAPI(title="Apartment Chatbot API with Qdrant", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse)
async def get_frontend():
    bot_image = "https://img.freepik.com/free-vector/graident-ai-robot-vectorart_78370-4114.jpg"
    user_image = "https://img.freepik.com/free-vector/blue-circle-with-white-user_78370-4707.jpg"

    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Apartment Chatbot</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        <link href="https://cdn.jsdelivr.net/npm/tailwindcss@2.2.19/dist/tailwind.min.css" rel="stylesheet">
        <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600&display=swap" rel="stylesheet">
        <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
        <style>
            body {{
                background: linear-gradient(135deg, #6b7280, #1e3a8a);
                font-family: 'Poppins', sans-serif;
                min-height: 100vh;
                display: flex;
                align-items: center;
                justify-content: center;
                overflow-x: hidden;
                animation: bgShift 15s ease infinite;
                background-size: 200% 200%;
            }}
            .chat-container {{
                max-width: 400px;
                width: 90%;
                position: fixed;
                bottom: 80px;
                right: 80px;
                background: rgba(255, 255, 255, 0.95);
                border-radius: 20px;
                box-shadow: 0 15px 30px rgba(0, 0, 0, 0.2);
                overflow: hidden;
                transition: all 0.3s ease;
                transform: scale(0);
                transform-origin: bottom right;
                opacity: 0;
                z-index: 1000;
            }}
            .chat-container.open {{
                transform: scale(1);
                opacity: 1;
            }}
            .chat-header {{
                background: linear-gradient(90deg, #3b82f6, #8b5cf6);
                color: white;
                padding: 15px;
                text-align: center;
                font-size: 1.3rem;
                font-weight: 600;
                border-radius: 20px 20px 0 0;
                position: relative;
                overflow: hidden;
            }}
            .chat-header::before {{
                content: '';
                position: absolute;
                top: 0;
                left: -100%;
                width: 100%;
                height: 100%;
                background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.2), transparent);
                animation: shimmer 4s infinite;
            }}
            .chat-box {{
                height: 300px;
                overflow-y: auto;
                padding: 15px;
                background: #f8fafc;
                scroll-behavior: smooth;
            }}
            .message {{
                margin: 10px 0;
                padding: 10px 15px;
                border-radius: 15px;
                max-width: 75%;
                word-wrap: break-word;
                box-shadow: 0 3px 8px rgba(0, 0, 0, 0.1);
                animation: fadeSlideIn 0.5s ease-out;
                transition: transform 0.2s ease, background 0.2s ease;
                font-size: 0.8rem;
            }}
            .message:hover {{
                transform: scale(1.02);
            }}
            .user-message {{
                background: #3b82f6;
                color: white;
                margin-left: auto;
                border-bottom-right-radius: 4px;
            }}
            .user-message:hover {{
                background: #2563eb;
            }}
            .bot-message {{
                background: #e2e8f0;
                color: #1e293b;
                margin-right: auto;
                border-bottom-left-radius: 4px;
            }}
            .bot-message:hover {{
                background: #d1d5db;
            }}
            .bot-message h2, .bot-message h3 {{
                margin: 0.5em 0;
                font-weight: 600;
                font-size: 1rem;
            }}
            .bot-message ul {{
                list-style-type: disc;
                margin: 0.5em 0;
                padding-left: 20px;
                font-size: 0.8rem;
            }}
            .bot-message li {{
                margin-bottom: 0.3em;
            }}
            .avatar {{
                width: 40px;
                height: 40px;
                border-radius: 50%;
                margin: 0 10px;
                border: 2px solid #ffffff;
                box-shadow: 0 2px 5px rgba(0, 0, 0, 0.1);
                transition: transform 0.3s ease;
            }}
            .avatar:hover {{
                transform: rotate(360deg);
            }}
            .message-container {{
                display: flex;
                align-items: flex-end;
                margin-bottom: 12px;
            }}
            .user-message-container {{
                justify-content: flex-end;
            }}
            .bot-message-container {{
                justify-content: flex-start;
            }}
            .typing-indicator {{
                display: none;
                margin: 10px;
                text-align: center;
            }}
            .typing-indicator span {{
                display: inline-block;
                width: 8px;
                height: 8px;
                background: #3b82f6;
                border-radius: 50%;
                margin: 0 3px;
                animation: pulse 0.8s ease-in-out infinite alternate;
            }}
            .typing-indicator span:nth-child(2) {{
                animation-delay: 0.2s;
            }}
            .typing-indicator span:nth-child(3) {{
                animation-delay: 0.4s;
            }}
            .input-group {{
                padding: 10px;
                background: #ffffff;
                border-top: 1px solid #e2e8f0;
            }}
            .input-group input {{
                border-radius: 20px;
                border: 1px solid #d1d5db;
                padding: 10px 15px;
                transition: all 0.3s ease;
                font-size: 0.9rem;
            }}
            .input-group input:focus {{
                box-shadow: 0 0 10px rgba(59, 130, 246, 0.3);
                border-color: #3b82f6;
                transform: scale(1.01);
            }}
            .input-group button {{
                border-radius: 20px;
                background: #3b82f6;
                padding: 10px 15px;
                transition: all 0.3s ease;
                font-size: 0.9rem;
            }}
            .input-group button:hover {{
                background: #2563eb;
                transform: translateY(-2px);
                box-shadow: 0 5px 15px rgba(59, 130, 246, 0.4);
            }}
            .chat-box::-webkit-scrollbar {{
                width: 6px;
            }}
            .chat-box::-webkit-scrollbar-thumb {{
                background: #3b82f6;
                border-radius: 10px;
            }}
            .chat-box::-webkit-scrollbar-track {{
                background: #e5e7eb;
            }}
            .chat-icon {{
                position: fixed;
                bottom: 20px;
                right: 20px;
                width: 60px;
                height: 60px;
                background: linear-gradient(135deg, #8b5cf6, #3b82f6);
                border-radius: 50%;
                display: flex;
                align-items: center;
                justify-content: center;
                box-shadow: 0 5px 15px rgba(0, 0, 0, 0.3);
                cursor: pointer;
                transition: transform 0.3s ease, box-shadow 0.3s ease;
                z-index: 1001;
            }}
            .chat-icon:hover {{
                transform: scale(1.1);
                box-shadow: 0 8px 20px rgba(0, 0, 0, 0.4);
            }}
            .chat-icon img {{
                width: 35px;
                height: 35px;
            }}
            @keyframes fadeSlideIn {{
                from {{
                    opacity: 0;
                    transform: translateY(20px);
                }}
                to {{
                    opacity: 1;
                    transform: translateY(0);
                }}
            }}
            @keyframes pulse {{
                from {{
                    transform: scale(1);
                    opacity: 0.7;
                }}
                to {{
                    transform: scale(1.3);
                    opacity: 1;
                }}
            }}
            @keyframes shimmer {{
                0% {{ left: -100%; }}
                100% {{ left: 100%; }}
            }}
            @keyframes bgShift {{
                0% {{ background-position: 0% 50%; }}
                50% {{ background-position: 100% 50%; }}
                100% {{ background-position: 0% 50%; }}
            }}
            @media (max-width: 480px) {{
                .chat-container {{
                    width: 95%;
                    bottom: 70px;
                    right: 60px;
                }}
                .chat-box {{
                    height: 250px;
                }}
                .chat-header {{
                    font-size: 1.1rem;
                    padding: 10px;
                }}
                .message {{
                    font-size: 0.75rem;
                }}
                .input-group input {{
                    font-size: 0.85rem;
                }}
                .input-group button {{
                    font-size: 0.85rem;
                }}
                .chat-icon {{
                    width: 50px;
                    height: 50px;
                    right: 10px;
                }}
                .chat-icon img {{
                    width: 30px;
                    height: 30px;
                }}
            }}
        </style>
    </head>
    <body>
        <div class="chat-icon" onclick="toggleChat()">
            <img src="https://img.icons8.com/ios-filled/50/ffffff/chat.png" alt="Chat Icon">
        </div>

        <div class="chat-container" id="chat-container">
            <div class="chat-header">Apartment Chatbot</div>
            <div id="chat-box" class="chat-box">
                <div class="bot-message-container">
                    <img src="{bot_image}" alt="Bot Avatar" class="avatar">
                    <div class="message bot-message">Hi! I'm your apartment assistant. Ask me about apartments, prices, or locations!</div>
                </div>
            </div>
            <div class="typing-indicator" id="typing-indicator">
                <span></span><span></span><span></span>
            </div>
            <div class="input-group p-3">
                <input type="text" id="query-input" class="form-control" placeholder="Ask about apartments..." />
                <button onclick="sendQuery()" class="btn btn-primary">Send</button>
            </div>
        </div>

        <script>
            const sessionId = localStorage.getItem('sessionId') || `${{Math.random().toString(36).substr(2, 9)}}`;
            localStorage.setItem('sessionId', sessionId);

            function toggleChat() {{
                const chatContainer = document.getElementById('chat-container');
                chatContainer.classList.toggle('open');
            }}

            async function sendQuery() {{
                const input = document.getElementById('query-input');
                const chatBox = document.getElementById('chat-box');
                const typingIndicator = document.getElementById('typing-indicator');
                const query = input.value.trim();
                if (!query) return;

                chatBox.innerHTML += `
                    <div class="message-container user-message-container">
                        <div class="message user-message">${{query}}</div>
                        <img src="{user_image}" alt="User Avatar" class="avatar">
                    </div>`;
                input.value = '';
                chatBox.scrollTop = chatBox.scrollHeight;

                typingIndicator.style.display = 'flex';

                try {{
                    const response = await fetch('/query', {{
                        method: 'POST',
                        headers: {{ 'Content-Type': 'application/json' }},
                        body: JSON.stringify({{ question: query, session_id: sessionId }})
                    }});

                    if (!response.ok) {{
                        throw new Error('Network response was not ok');
                    }}

                    const data = await response.json();
                    await new Promise(resolve => setTimeout(resolve, 1000));
                    typingIndicator.style.display = 'none';

                    chatBox.innerHTML += `
                        <div class="message-container bot-message-container">
                            <img src="{bot_image}" alt="Bot Avatar" class="avatar" onerror="this.src='https://via.placeholder.com/45?text=Bot';">
                            <div class="message bot-message">${{marked.parse(data.response)}}</div>
                        </div>`;
                    chatBox.scrollTop = chatBox.scrollHeight;
                }} catch (error) {{
                    typingIndicator.style.display = 'none';
                    chatBox.innerHTML += `
                        <div class="message-container bot-message-container">
                            <img src="{bot_image}" alt="Bot Avatar" class="avatar">
                            <div class="message bot-message text-danger">Error: ${{error.message}}</div>
                        </div>`;
                    chatBox.scrollTop = chatBox.scrollHeight;
                }}
            }}

            document.getElementById('query-input').addEventListener('keypress', (e) => {{
                if (e.key === 'Enter') sendQuery();
            }});
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)


@app.post("/query")
async def query_chatbot(request: QueryRequest):
    try:
        if chain is None:
            raise HTTPException(status_code=500, detail="QA chain is not initialized")

        chat_history = get_redis_chat_history(request.session_id)
        response = chain({"question": request.question, "chat_history": chat_history})
        response_text = response["answer"]

        save_redis_chat_history(request.session_id, request.question, response_text)

        lines = response_text.split("\n")
        formatted_response = []
        list_items = []
        current_apartment = None
        sub_bullets = []
        first_line = True
        closing_line = "How can I assist you further?"

        for line in lines:
            line = line.strip()
            if not line:
                continue

            if first_line:
                formatted_response.append(line)
                first_line = False
                continue

            if line == closing_line:
                if current_apartment:
                    list_items.append(f"<li>{current_apartment}<ul>{''.join(sub_bullets)}</ul></li>")
                    sub_bullets = []
                    current_apartment = None
                formatted_response.append(line)
                continue

            if "," not in line and "BHK" not in line and "sq.ft." not in line and "Floor" not in line and "Age:" not in line:
                if current_apartment:
                    list_items.append(f"<li>{current_apartment}<ul>{''.join(sub_bullets)}</ul></li>")
                    sub_bullets = []
                current_apartment = line
            else:
                if current_apartment:
                    sub_bullets.append(f"<li>{line}</li>")
                else:
                    list_items.append(f"<li>{line}</li>")

        if current_apartment:
            list_items.append(f"<li>{current_apartment}<ul>{''.join(sub_bullets)}</ul></li>")

        if list_items:
            formatted_response.insert(1, "<ul>" + "".join(list_items) + "</ul>")

        final_response = "<br>".join(formatted_response)
        return {"response": final_response}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}") from e


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)