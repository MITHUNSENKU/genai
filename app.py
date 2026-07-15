import os
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA
from tavily import TavilyClient
from groq import Groq
import json

# Load environment variables
load_dotenv()

# Page Config (Set title, favicon, and dark theme defaults)
st.set_page_config(
    page_title="Neural Oracle - Premium RAG & Web Assistant",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Glassmorphism Styling
st.markdown("""
<style>
    /* Google Fonts Import */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;600;700;800&display=swap');

    .stApp {
        background: radial-gradient(circle at top right, #0b0f19 0%, #080a0f 100%);
        color: #e2e8f0;
        font-family: 'Inter', sans-serif;
    }
    
    /* Glassmorphism Sidebar */
    section[data-testid="stSidebar"] {
        background-color: rgba(10, 12, 18, 0.95) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
    }
    
    /* Sidebar Section Divider */
    .sidebar-section {
        margin-bottom: 2rem;
        padding-bottom: 1rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Glowing Main Title */
    .main-title {
        font-family: 'Outfit', sans-serif;
        font-size: 3.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #a855f7 0%, #3b82f6 50%, #06b6d4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-top: 1rem;
        margin-bottom: 0.2rem;
        letter-spacing: -0.05em;
        filter: drop-shadow(0 0 15px rgba(168, 85, 247, 0.15));
    }
    
    .subtitle {
        font-family: 'Inter', sans-serif;
        font-size: 1.1rem;
        color: #94a3b8;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    /* File uploader custom style */
    .stFileUploader {
        border: 1px dashed rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 1.5rem;
        background-color: rgba(15, 23, 42, 0.3);
        transition: all 0.3s ease;
    }
    .stFileUploader:hover {
        border-color: #3b82f6;
        box-shadow: 0 0 10px rgba(59, 130, 246, 0.2);
    }
    
    /* Modern status indicators */
    .badge {
        display: inline-flex;
        align-items: center;
        padding: 0.2rem 0.6rem;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-left: 0.5rem;
    }
    .badge-active {
        background-color: rgba(16, 185, 129, 0.1);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.2);
    }
    .badge-missing {
        background-color: rgba(239, 68, 68, 0.1);
        color: #ef4444;
        border: 1px solid rgba(239, 68, 68, 0.2);
    }
    
    /* Custom style for suggestions card */
    .suggestion-card {
        background: rgba(30, 41, 59, 0.2);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        cursor: pointer;
        transition: all 0.2s ease;
    }
    .suggestion-card:hover {
        background: rgba(30, 41, 59, 0.4);
        border-color: #3b82f6;
        transform: translateY(-2px);
    }
</style>
""", unsafe_allow_html=True)

# Main Title & Subtitle
st.markdown('<h1 class="main-title">🌌 Neural Oracle</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">A premium Retrieval-Augmented Generation & Web Search intelligence hub</p>', unsafe_allow_html=True)

# Cache embedding model to speed up execution and reduce downloads on deployment
@st.cache_resource(show_spinner="⏳ Loading embedding engine (first run may take a moment)...")
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# --- SIDEBAR: Configuration & Upload ---
with st.sidebar:
    st.markdown("<h2 style='font-family:\"Outfit\"; margin-bottom: 0.5rem;'>⚙️ Configuration</h2>", unsafe_allow_html=True)
    
    # 1. API Keys Status Section
    st.markdown("<div class='sidebar-section'>", unsafe_allow_html=True)
    groq_configured = bool(os.getenv("GROQ_API_KEY"))
    tavily_configured = bool(os.getenv("TAVILY_API_KEY"))
    
    groq_badge = "<span class='badge badge-active'>Connected</span>" if groq_configured else "<span class='badge badge-missing'>Missing</span>"
    tavily_badge = "<span class='badge badge-active'>Connected</span>" if tavily_configured else "<span class='badge badge-missing'>Missing</span>"
    
    st.markdown(f"**Groq Brain:** {groq_badge}", unsafe_allow_html=True)
    st.markdown(f"**Tavily Search:** {tavily_badge}", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Optional Manual Override Inputs
    with st.expander("🔑 Override API Keys (Optional)", expanded=False):
        user_groq = st.text_input("Groq API Key", type="password")
        user_tavily = st.text_input("Tavily API Key", type="password")
        
    # Override if user enters manual keys, otherwise fall back to environment variables
    groq_api_key = user_groq if user_groq else os.getenv("GROQ_API_KEY")
    tavily_api_key = user_tavily if user_tavily else os.getenv("TAVILY_API_KEY")
        
    st.markdown("<div class='sidebar-section'>", unsafe_allow_html=True)
    st.markdown("<h3 style='font-family:\"Outfit\"; margin-bottom: 0.5rem;'>🧠 Assistant Mode</h3>", unsafe_allow_html=True)
    mode = st.radio(
        label="Select Query Strategy",
        options=["💬 General Chat", "📄 Document QA", "🌐 Web Search", "⚡ Hybrid Mind", "🤖 Agent Mode"],
        help="• General Chat: Direct, natural conversation with the AI.\n• Document QA: Context is limited to your uploaded PDF.\n• Web Search: Uses real-time search queries.\n• Hybrid Mind: First searches the document, falling back to the web if needed.\n• Agent Mode: Uses tool-calling (web search, weather, document search) to answer dynamically.",
        label_visibility="collapsed"
    )
    st.markdown("</div>", unsafe_allow_html=True)
    
    # PDF Uploading
    st.markdown("<div class='sidebar-section'>", unsafe_allow_html=True)
    st.markdown("<h3 style='font-family:\"Outfit\"; margin-bottom: 0.5rem;'>1. Upload Context Document</h3>", unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload PDF context", type="pdf", label_visibility="collapsed")
    
    if uploaded_file is not None:
        file_changed = ("uploaded_file_name" not in st.session_state) or (st.session_state.uploaded_file_name != uploaded_file.name)
        
        if "vector_store" not in st.session_state or file_changed:
            with st.spinner("⏳ Loading embeddings & indexing PDF..."):
                try:
                    # 1. Parse PDF
                    reader = PdfReader(uploaded_file)
                    text = ""
                    for page in reader.pages:
                        extracted = page.extract_text()
                        if extracted:
                            text += extracted
                    
                    if not text.strip():
                        st.error("❌ The uploaded PDF contains no extractable text.")
                        st.stop()
                    
                    # 2. Chunk Text
                    text_splitter = RecursiveCharacterTextSplitter(
                        chunk_size=500,
                        chunk_overlap=50,
                        separators=["\n\n", "\n", " ", ""]
                    )
                    chunks = text_splitter.split_text(text)
                    
                    # 3. Embed & Vector Store (Chroma)
                    embeddings = load_embeddings()
                    vector_store = Chroma.from_texts(
                        texts=chunks,
                        embedding=embeddings,
                        persist_directory="./chroma_db"
                    )
                    
                    st.session_state.vector_store = vector_store
                    st.session_state.uploaded_file_name = uploaded_file.name
                    st.session_state.messages = []  # Clear history on new upload
                    st.success("✅ Document indexed successfully!")
                except Exception as e:
                    st.error(f"❌ Indexing error: {str(e)}")
                    st.stop()
                    
        st.markdown(f"🟢 **Active Context:** {uploaded_file.name}")
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Model parameters expander
    with st.expander("🛠️ Advanced Settings", expanded=False):
        temperature = st.slider("Model Temperature", min_value=0.0, max_value=1.0, value=0.0, step=0.1)
        model_name = st.selectbox(
            "Select Brain Model",
            options=["llama-3.1-8b-instant", "llama-3.3-70b-versatile", "mixtral-8x7b-32768"],
            index=0
        )
        
    st.markdown("<div style='margin-top: 2rem;'>", unsafe_allow_html=True)
    if st.button("🧹 Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

# Initialize API clients
llm = None
if groq_api_key:
    llm = ChatGroq(
        model_name=model_name,
        temperature=temperature,
        api_key=groq_api_key
    )

tavily_client = None
if tavily_api_key:
    tavily_client = TavilyClient(api_key=tavily_api_key)

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- AGENT TOOLS AND SCHEMAS ---
agent_tools_schema = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a given city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g. 'Tokyo'"}
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current or factual information. Use for recent events, live data, or anything you're unsure about.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "document_search",
            "description": "Search the uploaded PDF document for relevant information. Use this if the user asks about the uploaded document, PDF content, or file details.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query to look up in the document"}
                },
                "required": ["query"],
            },
        },
    }
]

def agent_get_weather(city):
    return f"The weather in {city} is sunny with a temperature of 22°C."

def agent_web_search(query, tavily_client):
    if not tavily_client:
        return "Error: Tavily API key is not configured."
    try:
        results = tavily_client.search(query, max_results=3)
        snippets = []
        for r in results.get("results", []):
            snippets.append(f"- {r['title']}: {r['content'][:300]}")
        return "\n".join(snippets) if snippets else "No results found."
    except Exception as e:
        return f"Error executing Tavily search: {str(e)}"

def agent_document_search(query, vector_store):
    if not vector_store:
        return "Error: No PDF context has been uploaded yet. Please upload a PDF first."
    try:
        docs = vector_store.as_retriever(search_kwargs={"k": 3}).invoke(query)
        snippets = []
        for idx, doc in enumerate(docs):
            snippets.append(f"[Chunk {idx+1}] {doc.page_content}")
        return "\n\n".join(snippets) if snippets else "No relevant information found in the document."
    except Exception as e:
        return f"Error searching document: {str(e)}"

def query_tool_agent(query, model_name, temperature, groq_api_key, tavily_client, vector_store):
    client = Groq(api_key=groq_api_key)
    
    # Construct message list from session state
    messages = []
    for msg in st.session_state.messages[:-1]:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": query})
    
    with st.status("🧠 Agent is thinking and executing tools...", expanded=True) as status:
        # First API Call
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            tools=agent_tools_schema,
            tool_choice="auto",
            temperature=temperature
        )
        
        response_message = response.choices[0].message
        
        if response_message.tool_calls:
            # Format tool calls for serialization
            tool_calls_list = []
            for tc in response_message.tool_calls:
                tool_calls_list.append({
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments
                    }
                })
            
            messages.append({
                "role": "assistant",
                "content": response_message.content or "",
                "tool_calls": tool_calls_list
            })
            
            for tc in response_message.tool_calls:
                function_name = tc.function.name
                function_args = json.loads(tc.function.arguments)
                
                status.write(f"🔄 Calling tool `{function_name}` with arguments: `{function_args}`")
                
                if function_name == "get_weather":
                    tool_output = agent_get_weather(city=function_args.get("city"))
                elif function_name == "web_search":
                    tool_output = agent_web_search(query=function_args.get("query"), tavily_client=tavily_client)
                elif function_name == "document_search":
                    tool_output = agent_document_search(query=function_args.get("query"), vector_store=vector_store)
                else:
                    tool_output = "Error: Unknown function"
                
                status.write(f"📥 Tool `{function_name}` returned output.")
                with status.expander(f"👁️ View Output of `{function_name}`"):
                    st.code(tool_output)
                
                messages.append({
                    "tool_call_id": tc.id,
                    "role": "tool",
                    "name": function_name,
                    "content": tool_output,
                })
            
            status.write("✍️ Synthesizing final response...")
            second_response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temperature
            )
            final_answer = second_response.choices[0].message.content
            status.update(label="✅ Answer generated using tools!", state="complete", expanded=False)
            return final_answer, [], True
        else:
            status.update(label="✅ Direct response generated!", state="complete", expanded=False)
            return response_message.content, [], False

def query_general_chat(query, llm):
    messages = []
    for msg in st.session_state.messages[:-1]:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": query})
    ans = llm.invoke(messages).content
    return ans, [], False

# --- CORE INFERENCE LOGIC ---
def query_document_qa(query, vector_store, llm):
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True
    )
    res = qa_chain.invoke({"query": query})
    return res["result"], res["source_documents"], False

def query_web_search(query, llm, tavily_client):
    if not tavily_client:
        return "Error: Tavily API key is not configured.", [], False
    
    results = tavily_client.search(query, max_results=3)
    snippets = []
    for r in results.get("results", []):
        snippets.append(f"- {r['title']}: {r['content']}")
    web_context = "\n".join(snippets)
    
    system_prompt = (
        "You are a helpful AI assistant. Answer the user's query using the provided web search results. "
        "Format your answer cleanly with bullet points, and cite sources where relevant."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Web Search Context:\n{web_context}\n\nQuery: {query}"}
    ]
    ans = llm.invoke(messages).content
    return ans, [], True

def query_hybrid_mind(query, vector_store, llm, tavily_client):
    # 1. Check Document RAG first
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(query)
    context = "\n\n".join([d.page_content for d in docs])
    
    system_prompt = (
        "You are an AI assistant. Answer the user's query based ONLY on the provided document context. "
        "If the document context does not contain enough information to answer the query, reply EXACTLY with 'CONTEXT_INSUFFICIENT' and nothing else."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Context:\n{context}\n\nQuery: {query}"}
    ]
    ans = llm.invoke(messages).content
    
    # 2. Fall back to Tavily Web Search if needed
    if "CONTEXT_INSUFFICIENT" in ans:
        if tavily_client:
            return query_web_search(query, llm, tavily_client)
        else:
            return "I couldn't find sufficient information in the document context, and Web Search (Tavily) is not configured.", docs, False
    
    return ans, docs, False

# --- UI WORKSPACE ---
# Display past conversations
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander("🔍 View Referenced Context Chunks"):
                for idx, doc in enumerate(msg["sources"]):
                    st.markdown(f"**Chunk {idx+1}:**")
                    st.write(doc)
                    st.markdown("---")

# Quick Suggestion prompts if history is empty
if not st.session_state.messages:
    st.markdown("<p style='text-align: center; color: #64748b;'>Choose a quick prompt to start querying:</p>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    
    suggested_prompt = None
    with col1:
        if st.button("📝 Summarize the active document", use_container_width=True):
            suggested_prompt = "Summarize the key points of the uploaded document."
    with col2:
        if st.button("🌐 What are the latest trends in AI?", use_container_width=True):
            suggested_prompt = "What are the latest global trends in Artificial Intelligence?"
    with col3:
        if st.button("⚖️ AI Regulation Updates", use_container_width=True):
            suggested_prompt = "What are the latest developments in AI regulation?"
            
    if suggested_prompt:
        # Inject suggested prompt into session state
        st.session_state.suggested_prompt = suggested_prompt
        st.rerun()

# Determine user input
user_query = None
if "suggested_prompt" in st.session_state:
    user_query = st.session_state.pop("suggested_prompt")
else:
    user_query = st.chat_input("Ask anything to the Oracle...")

# Handle active query
if user_query:
    # 1. Error checks
    if not groq_api_key:
        st.error("❌ Groq API key is missing. Please set the GROQ_API_KEY in the sidebar override or `.env` file.")
        st.stop()
    
    if "Document" in mode or "Hybrid" in mode:
        if "vector_store" not in st.session_state:
            st.error("⚠️ Document or Hybrid mode selected, but no PDF context has been uploaded. Please upload a PDF first.")
            st.stop()
            
    # 2. Display User Prompt
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)
        
    # 3. Generate Assistant Response
    with st.chat_message("assistant"):
        with st.spinner("Invoking neural channels..."):
            try:
                # Execute selected strategy
                if mode == "💬 General Chat":
                    answer, docs, was_web = query_general_chat(user_query, llm)
                elif mode == "📄 Document QA":
                    answer, docs, was_web = query_document_qa(user_query, st.session_state.vector_store, llm)
                elif mode == "🌐 Web Search":
                    answer, docs, was_web = query_web_search(user_query, llm, tavily_client)
                elif mode == "⚡ Hybrid Mind":
                    answer, docs, was_web = query_hybrid_mind(user_query, st.session_state.vector_store, llm, tavily_client)
                elif mode == "🤖 Agent Mode":
                    answer, docs, was_web = query_tool_agent(user_query, model_name, temperature, groq_api_key, tavily_client, st.session_state.vector_store if "vector_store" in st.session_state else None)
                    
                st.markdown(answer)
                
                # Format sources list to serializable format
                sources_serializable = [doc.page_content for doc in docs] if docs else []
                
                # Show expander for referenced document sources
                if sources_serializable and not was_web:
                    with st.expander("🔍 View Referenced Context Chunks"):
                        for idx, content in enumerate(sources_serializable):
                            st.markdown(f"**Chunk {idx+1}:**")
                            st.write(content)
                            st.markdown("---")
                elif was_web:
                    st.info("ℹ️ Results retrieved via real-time web search.")
                
                # Save to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources_serializable
                })
            except Exception as e:
                st.error(f"❌ Error during response generation: {str(e)}")
