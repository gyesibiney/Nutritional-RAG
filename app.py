import streamlit as st
import os
import supabase
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Nutrition RAG Assistant",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize clients with caching
@st.cache_resource
def init_supabase_client():
    try:
        supabase_url = os.environ.get("SUPABASE_URL")
        supabase_key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
        
        if not supabase_url or not supabase_key:
            st.error("Missing Supabase credentials in environment variables")
            return None
            
        return supabase.create_client(supabase_url, supabase_key)
    except Exception as e:
        st.error(f"Failed to initialize Supabase client: {e}")
        return None

@st.cache_resource
def init_openai_client():
    try:
        openai_api_key = os.environ.get("OPENAI_API_KEY")
        if not openai_api_key:
            st.error("Missing OpenAI API key in environment variables")
            return None
        return OpenAI(api_key=openai_api_key)
    except Exception as e:
        st.error(f"Failed to initialize OpenAI client: {e}")
        return None

# Initialize clients
supabase_client = init_supabase_client()
openai_client = init_openai_client()

def get_embedding(text):
    """Get embedding for text using OpenAI"""
    if not openai_client:
        raise Exception("OpenAI client not initialized")
        
    response = openai_client.embeddings.create(
        model="text-embedding-3-small",  # 1536-dim; matches your table
        input=text
    )
    return response.data[0].embedding

def search_documents(query, match_count=5):
    """Search for relevant documents in Supabase"""
    if not supabase_client:
        raise Exception("Supabase client not initialized")
        
    query_embedding = get_embedding(query)
    
    result = supabase_client.rpc(
        'match_documents',
        {
            'query_embedding': query_embedding,
            'match_count': match_count,
            'filter': {'source': 'human-nutrition-text.pdf'}
        }
    ).execute()
    
    return result.data

def ask_nutrition_question(question):
    """Main function to answer nutrition questions with strict RAG"""
    # Search for relevant documents
    chunks = search_documents(question)
    
    # Build context with page numbers
    context = "\n\n".join([
        f"[{i+1}] (Page {chunk.get('metadata', {}).get('page', 'N/A')}) {chunk.get('content', '')}"
        for i, chunk in enumerate(chunks)
    ]) if chunks else ""
    
    # If nothing relevant found
    if not context:
        return {
           
            "sources": []
        }
    
    # Ask the model with strict instructions
    completion = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.2,
        messages=[
            {
                "role": "system",
                "content": """You are a strict RAG assistant. Answer ONLY using the CONTEXT.
                
                Cite sources like [1], [2] and include page numbers (e.g., p. 5)."""
            },
            {
                "role": "user", 
                "content": f"QUESTION: {question}\nCONTEXT:\n{context}"
            }
        ],
    )
    
    answer = completion.choices[0].message.content
    
    return {
        "answer": answer,
        "sources": chunks or []
    }

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .answer-box {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    .source-box {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        border-left: 3px solid #ff6b6b;
    }
    .sidebar .sidebar-content {
        background-color: #f8f9fa;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.title("Nutrition RAG Settings")
    st.markdown("---")
    
    st.subheader("About")
    st.markdown("""
    This assistant answers questions about human nutrition using the 
    **Human Nutrition: 2020 Edition** textbook.
    
    It uses:
    - **RAG** (Retrieval-Augmented Generation)
    - **Vector Search** with Supabase
    - **GPT-4o-mini** for answers
    """)
    
    st.markdown("---")
    st.subheader("Example Questions")
    example_questions = [
        "What are nonessential fatty acids?",
        "What is Body Mass Index?",
        "What are the benefits of physical activity?",
        "Tell me about chromium in human nutrition",
        "What factors affect energy intake?"
    ]
    
    for question in example_questions:
        if st.button(question, key=question):
            st.session_state.user_question = question

# Main content
st.markdown('<div class="main-header"> Nutrition RAG Assistant</div>', unsafe_allow_html=True)
st.markdown("Ask questions about human nutrition and get answers from the textbook!")

# Initialize session state
if 'user_question' not in st.session_state:
    st.session_state.user_question = ""
if 'conversation' not in st.session_state:
    st.session_state.conversation = []

# Question input
user_question = st.text_input(
    " Ask a nutrition question:",
    value=st.session_state.user_question,
    placeholder="e.g., What are nonessential fatty acids?"
)

# Process question when submitted
if user_question and user_question != st.session_state.get('last_question', ''):
    if not supabase_client or not openai_client:
        st.error("Clients not initialized. Please check your environment variables.")
    else:
        with st.spinner("Searching nutrition database..."):
            try:
                # Get answer from RAG system
                result = ask_nutrition_question(user_question)
                
                # Add to conversation history
                st.session_state.conversation.append({
                    "question": user_question,
                    "answer": result["answer"],
                    "sources": result["sources"]
                })
                
                st.session_state.last_question = user_question
                
            except Exception as e:
                st.error(f"Error processing question: {e}")

# Display conversation history (newest first)
for i, conv in enumerate(reversed(st.session_state.conversation)):
    with st.container():
        st.markdown(f"### ❓ {conv['question']}")
        
        # Answer
        with st.expander("View Answer", expanded=(i == 0)):
            st.markdown(f'<div class="answer-box">{conv["answer"]}</div>', unsafe_allow_html=True)
            
            # Sources
            if conv['sources']:
                st.markdown("#### 📚 Sources Used:")
                for j, source in enumerate(conv['sources']):
                    page = source.get('metadata', {}).get('page', 'N/A')
                    content = source.get('content', '')
                    similarity = source.get('similarity', 0)
                    
                    with st.container():
                        st.markdown(f'<div class="source-box">', unsafe_allow_html=True)
                        st.markdown(f"**Source {j+1}** (Page {page}, Similarity: {similarity:.3f})")
                        st.markdown(f"*{content}*")
                        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("---")

# Clear conversation button
if st.session_state.conversation:
    if st.button("🗑️ Clear Conversation"):
        st.session_state.conversation = []
        st.session_state.last_question = ""
        st.rerun()

# Database info in sidebar
if supabase_client:
    with st.sidebar:
        st.markdown("---")
        st.subheader("Database Info")
        try:
            # Count documents in chunks table
            result = supabase_client.from_('chunks').select('id', count='exact').limit(1).execute()
            count = result.count if hasattr(result, 'count') else len(result.data) if result.data else 0
            st.markdown(f"**Documents in database:** {count}")
        except:
            st.markdown("**Documents in database:** Unable to count")