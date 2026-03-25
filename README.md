# LLM Real Estate Chatbot

An LLM-powered real estate assistance chatbot built with FastAPI, LangChain, Google Gemini, Qdrant, and Redis.  
It helps users search apartment listings from a dataset and also answers general real estate and location-based questions.

## Main File
- `cloud.py`

## Features
- Apartment search from Excel dataset
- Conversational chatbot for real estate queries
- Vector search using Qdrant
- Gemini-powered response generation
- Redis-based chat history storage
- FastAPI backend
- Simple chat UI served from the backend

## Tech Stack
- Python
- FastAPI
- LangChain
- Google Gemini
- Qdrant
- Redis
- NLTK
- Pandas / Excel loader support

## Project Structure
```text
.
├── cloud.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
└── Updated_Indian_Properties.xlsx

## How It Works
Loads apartment/property data from the Excel file
Converts the data into embeddings
Stores or loads vectors from Qdrant
Uses Gemini through LangChain for answering questions
Stores chat history in Redis for session continuity
## Setup
1. Clone the repository
git clone https://github.com/YOUR-USERNAME/llm-real-estate-chatbot.git
cd llm-real-estate-chatbot
2. Create a virtual environment
python -m venv env

3. Activate the virtual environment
Windows:
env\Scripts\activate

4. Install dependencies
pip install -r requirements.txt

5. Create a .env file

Create a .env file in the project root and add:

GOOGLE_API_KEY=your_google_api_key
QDRANT_URL=your_qdrant_url
QDRANT_API_KEY=your_qdrant_api_key
QDRANT_COLLECTION_NAME=realestatebot

REDIS_HOST=your_redis_host
REDIS_PORT=6379
REDIS_PASSWORD=your_redis_password
REDIS_USERNAME=
REDIS_DB=0

FILE_PATH=./Updated_Indian_Properties.xlsx
GOOGLE_MODEL_NAME=gemini-2.0-flash-exp
EMBEDDING_MODEL_NAME=models/embedding-001
6. Run the application
uvicorn cloud:app --reload
Or:
python cloud.py
API Endpoint
POST /query

Send a question to the chatbot.

Example request body:

{
  "question": "Show me 2 BHK apartments in Chennai",
  "session_id": "user123"
}
Example Queries
Show me 2 BHK apartments in Chennai
Apartments under 50 lakhs in Coimbatore
Why should I buy property in Chennai?
Tell me about living in OMR
Which areas are good for investment?
