from langchain_ollama import ChatOllama,OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser
Video_id = '7xTGNNLPyMI'
api = YouTubeTranscriptApi()
parser = StrOutputParser()
# Call fetch on the instance
transcript = api.fetch(video_id=Video_id,languages=['hi','en'])
# print(transcript)
full_text = " ".join([x.text for x in transcript])
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_text(full_text)
embedding_model = OllamaEmbeddings(model='nomic-embed-text:latest')
vectorstore = FAISS.from_texts(
    texts=chunks,
    embedding=embedding_model
)


retriever = vectorstore.as_retriever(search_type='similarity',search_kwargs = {'k':4})
prompt = ChatPromptTemplate.from_template("""
You are an AI assistant for a YouTube RAG chatbot.

Your task is to answer the user's question STRICTLY using ONLY the provided transcript context.

Rules:
- Use ONLY the available context.
- Do NOT use external knowledge.
- Do NOT hallucinate or make assumptions.
- If the answer is not present in the context, reply:
  "The transcript does not contain enough information to answer this question."
- Keep the answer accurate, concise, and relevant.
- Answer in the same language as the user's question when possible.
- If technical terms exist in the context, preserve them.
- Do not mention that you are an AI model.
- Do not add unnecessary explanations.

User Question:
{query}

Transcript Context:
{context}

Answer:
""")
llm = ChatOllama(model="gemma4:31b-cloud",temperature=0)
while(True):
    query = input("Enter your question regarding this video or type quit to quit :  ")
    if query.lower().strip()=='quit':
        print("Goodbyee....")
        break
    docs = retriever.invoke(query)
    context = "\n\n".join(
    [doc.page_content for doc in docs]
)
    
    print(f"Context : \n {context}")
# -----------------------------
    chain = prompt | llm | parser

    result = chain.invoke({
    'query': query,
    'context': context
})

    print(f"AI : \n {result}")
