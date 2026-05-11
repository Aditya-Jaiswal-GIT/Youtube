import streamlit as st
from urllib.parse import urlparse, parse_qs

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="YouTube RAG Chatbot",
    page_icon="🎥",
    layout="wide"
)

st.title("🎥Tubebot")
st.write("Paste a YouTube link and ask questions about the video.")

# =========================================================
# SESSION STATE
# =========================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

# =========================================================
# FUNCTIONS
# =========================================================

def extract_video_id(url):

    parsed_url = urlparse(url)

    if "youtu.be" in parsed_url.netloc:
        return parsed_url.path[1:]

    if "youtube.com" in parsed_url.netloc:
        return parse_qs(parsed_url.query).get("v", [None])[0]

    return None


def seconds_to_timestamp(seconds):

    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)

    if hours > 0:
        return f"{hours:02}:{minutes:02}:{seconds:02}"

    return f"{minutes:02}:{seconds:02}"


@st.cache_resource
def load_embedding_model():

    return OllamaEmbeddings(
        model='nomic-embed-text:latest'
    )


@st.cache_resource
def load_llm():

    return ChatOllama(
        model="gemma4:31b-cloud"
    )


def build_vectorstore(video_id):

    api = YouTubeTranscriptApi()

    transcript = api.fetch(
        video_id=video_id,
        languages=['en', 'hi']
    )

    chunks = []
    metadatas = []

    # =========================================================
    # BETTER CHUNKING
    # =========================================================

    window_size = 8

    for i in range(0, len(transcript), window_size):

        chunk = transcript[i:i + window_size]

        text = " ".join([x.text for x in chunk])

        start_time = chunk[0].start
        end_time = chunk[-1].start + chunk[-1].duration

        chunks.append(text)

        metadatas.append({
            "start": start_time,
            "end": end_time
        })

    embedding_model = load_embedding_model()

    vectorstore = FAISS.from_texts(
        texts=chunks,
        embedding=embedding_model,
        metadatas=metadatas
    )

    return vectorstore


# =========================================================
# USER INPUT
# =========================================================

youtube_url = st.text_input(
    "Paste YouTube URL"
)

# =========================================================
# PROCESS VIDEO
# =========================================================

if youtube_url:

    video_id = extract_video_id(youtube_url)

    if not video_id:
        st.error("Invalid YouTube URL")
        st.stop()

    st.video(youtube_url)

    with st.spinner("Processing transcript..."):

        try:

            vectorstore = build_vectorstore(video_id)

            retriever = vectorstore.as_retriever(
                search_type='similarity',
                search_kwargs={'k': 5}
            )

            st.success("Video processed successfully!")

        except Exception as e:

            st.error(f"Error: {e}")
            st.stop()

    # =========================================================
    # DISPLAY OLD CHATS
    # =========================================================

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.write(message["content"])

    # =========================================================
    # CHAT INPUT
    # =========================================================

    query = st.chat_input(
        "Ask a question about the video..."
    )

    if query:

        # =========================================================
        # SHOW USER MESSAGE
        # =========================================================

        st.chat_message("user").write(query)

        # =========================================================
        # SAVE USER MESSAGE
        # =========================================================

        st.session_state.messages.append({
            "role": "user",
            "content": query
        })

        with st.spinner("Generating answer..."):

            docs = retriever.invoke(query)

            # =========================================================
            # FORMAT CONTEXT WITH TIMESTAMPS
            # =========================================================

            formatted_context = []

            for doc in docs:

                start = seconds_to_timestamp(
                    doc.metadata['start']
                )

                end = seconds_to_timestamp(
                    doc.metadata['end']
                )

                formatted_context.append(
                    f"[{start} - {end}]\n{doc.page_content}"
                )

            context = "\n\n".join(formatted_context)

            # =========================================================
            # CHAT HISTORY
            # =========================================================

            chat_history = ""

            for msg in st.session_state.messages:

                role = msg["role"]
                content = msg["content"]

                chat_history += f"{role}: {content}\n"

            # =========================================================
            # PROMPT
            # =========================================================

            prompt = ChatPromptTemplate.from_template("""
You are an AI assistant for a YouTube RAG chatbot.

Your task is to answer the user's question STRICTLY using ONLY the provided transcript context.

Rules:
- Use ONLY the transcript context.
- Do NOT hallucinate.
- Do NOT use external knowledge.
- Use previous conversation for continuity.
- If the answer is unavailable, say:
  "The transcript does not contain enough information."
- Give a clear and detailed answer.
- At the END of the answer, mention the relevant timestamps naturally.
- Do NOT mention timestamps inside the explanation.
- Format timestamps like:
  Explained in: 02:10 - 03:20

Previous Conversation:
{chat_history}

Question:
{query}

Transcript Context:
{context}

Answer:
""")

            llm = load_llm()

            parser = StrOutputParser()

            chain = prompt | llm | parser

            result = chain.invoke({
                'query': query,
                'context': context,
                'chat_history': chat_history
            })

        # =========================================================
        # SHOW AI RESPONSE
        # =========================================================

        st.chat_message("assistant").write(result)

        # =========================================================
        # SAVE AI RESPONSE
        # =========================================================

        st.session_state.messages.append({
            "role": "assistant",
            "content": result
        })

        # =========================================================
        # CLICKABLE TIMESTAMPS
        # =========================================================

        st.subheader("⏱ Jump to Relevant Parts")

        shown = set()

        for doc in docs:

            start_sec = int(doc.metadata['start'])
            end_sec = int(doc.metadata['end'])

            if start_sec in shown:
                continue

            shown.add(start_sec)

            start = seconds_to_timestamp(start_sec)
            end = seconds_to_timestamp(end_sec)

            youtube_link = (
                f"https://www.youtube.com/watch?v={video_id}&t={start_sec}s"
            )

            st.markdown(
                f"### [▶ {start} - {end}]({youtube_link})"
            )

            st.write(doc.page_content)

            st.divider()