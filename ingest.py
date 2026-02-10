# # ingest.py
# # pip install pypdf2 tiktoken supabase openai tqdm python-dotenv

# import os, uuid, re
# import PyPDF2
# import tiktoken
# from supabase import create_client, Client
# from openai import OpenAI
# from tqdm import tqdm
# from dotenv import load_dotenv, find_dotenv

# # --- Load environment
# load_dotenv(find_dotenv(usecwd=True))

# SUPABASE_URL = os.environ.get("SUPABASE_URL")
# SUPABASE_SERVICE_ROLE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
# OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

# # --- Config
# PDF_PATH = "human-nutrition-text.pdf"
# DOC_ID = "nutrition-v1"
# EMBED_MODEL = "text-embedding-3-small"
# BATCH_EMBED = 100
# BATCH_INSERT = 200

# # Sentence chunking params
# SENTS_PER_CHUNK = 20
# SENT_OVERLAP = 2
# MAX_TOKENS = 1300
# MIN_TOKENS = 50

# enc = tiktoken.get_encoding("cl100k_base")

# def fix_pdf_spacing(text: str) -> str:
#     """
#     Comprehensive fix for PDF spacing issues where spaces are inserted 
#     in the middle of words due to PDF extraction
#     """
#     # First, clean up basic formatting
#     text = text.replace("\r", " ")
#     text = re.sub(r"--\s*\n\s*", "", text)
#     text = re.sub(r"\s*\n", "\n", text)
#     text = re.sub(r"[ \t]+", " ", text)
#     text = text.replace("\n", " ").strip()
    
#     # Fix the main spacing issue: remove spaces between letters in words
#     # This pattern identifies words broken by spaces in the middle
#     def fix_word(match):
#         word = match.group(0)
#         # Remove spaces between letters but keep spaces between words
#         return word.replace(' ', '')
    
#     # Pattern to find sequences of letters with spaces in between
#     # This matches: letter space letter space letter etc.
#     text = re.sub(r'\b(?:[a-zA-Z] )+[a-zA-Z]\b', fix_word, text)
    
#     # Additional fix for common patterns with 2-3 letter fragments
#     text = re.sub(r'\b([a-zA-Z]{1,3}) ([a-zA-Z]{2,})\b', r'\1\2', text)
#     text = re.sub(r'\b([a-zA-Z]{2,}) ([a-zA-Z]{1,3})\b', r'\1\2', text)
    
#     # Final cleanup: remove extra spaces
#     text = re.sub(r' +', ' ', text)
    
#     return text.strip()

# def split_sentences(text: str):
#     """Split text into sentences"""
#     sents = re.split(r'(?<=[.!?])\s+', text.strip())
#     return [s.strip() for s in sents if s.strip()]

# def chunk_page_by_sentences(text: str, 
#                           sents_per_chunk: int = SENTS_PER_CHUNK,
#                           overlap: int = SENT_OVERLAP,
#                           max_tokens: int = MAX_TOKENS,
#                           min_tokens: int = MIN_TOKENS):
#     """Chunk text by sentences with overlap"""
#     sents = split_sentences(text)
#     i = 0
#     step = max(1, sents_per_chunk - overlap)
#     chunks = []
    
#     while i < len(sents):
#         piece = sents[i:i + sents_per_chunk]
#         chunk = " ".join(piece)
        
#         # enforce token limits
#         ids = enc.encode(chunk)
#         while max_tokens and len(ids) > max_tokens and len(piece) > 1:
#             piece = piece[:-1]
#             chunk = " ".join(piece)
#             ids = enc.encode(chunk)

#         if len(ids) >= min_tokens:
#             chunks.append(chunk)
        
#         i += step
    
#     return chunks

# def pdf_pages(path: str):
#     """Extract text from PDF using PyPDF2"""
#     with open(path, 'rb') as file:
#         reader = PyPDF2.PdfReader(file)
#         for i in range(len(reader.pages)):
#             txt = reader.pages[i].extract_text() or ""
#             # Apply the spacing fix to each page
#             yield (i + 1, fix_pdf_spacing(txt))

# def main():
#     # Initialize clients
#     sb = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)
#     client = OpenAI(api_key=OPENAI_API_KEY)

#     # Optional: keep the table clean for this document
#     sb.table("chunks").delete().eq("doc_id", DOC_ID).execute()

#     print("Reading PDF by pages...")
#     pages = list(pdf_pages(PDF_PATH))

#     # Test the first page to show before/after
#     if pages:
#         page_num, cleaned_text = pages[0]
#         print(f"\nSample of cleaned text from page {page_num}:")
#         sample = cleaned_text[:500] + "..." if len(cleaned_text) > 500 else cleaned_text
#         print(sample)
#         print()

#     # Build chunks with page metadata
#     inputs, metas = [], []
#     print(f"Chunking ({SENTS_PER_CHUNK} sentences per chunk, {SENT_OVERLAP} overlap)...")
#     for page_num, text in pages:
#         if not text:
#             continue
#         for chunk in chunk_page_by_sentences(text):
#             inputs.append(chunk)
#             metas.append({"page": page_num, "source": PDF_PATH})
    
#     print(f"✓ Built {len(inputs)} chunks from {PDF_PATH}")

#     # Generate embeddings
#     vectors = []
#     print("Generating embeddings...")
#     for i in tqdm(range(0, len(inputs), BATCH_EMBED), desc="Embedding"):
#         batch = inputs[i:i + BATCH_EMBED]
#         resp = client.embeddings.create(model=EMBED_MODEL, input=batch)
#         vectors.extend([d.embedding for d in resp.data])

#     # Prepare rows
#     rows = []
#     for idx, (content, emb, meta) in enumerate(zip(inputs, vectors, metas)):
#         rows.append({
#             "doc_id": DOC_ID,
#             "chunk_index": idx,
#             "content": content,
#             "metadata": meta,
#             "embedding": emb
#         })

#     print("Uploading to Supabase...")
#     for j in tqdm(range(0, len(rows), BATCH_INSERT), desc="Uploading"):
#         sb.table("chunks").insert(rows[j:j+BATCH_INSERT]).execute()

#     print(f"✓ Done! Inserted {len(rows)} chunks for doc_id={DOC_ID}")

# if __name__ == "__main__":
#     main()


#!/usr/bin/env python3
"""
Basic PDF ingestion for Nutritional RAG - Text only
"""
import os, re, uuid
import PyPDF2
import tiktoken
from supabase import create_client
from openai import OpenAI
from tqdm import tqdm
from dotenv import load_dotenv
import argparse
from pathlib import Path

load_dotenv()

# Configuration
DEFAULT_CONFIG = {
    'pdf_path': 'human-nutrition-text.pdf',
    'doc_id': 'nutrition-v1',
    'embed_model': 'text-embedding-3-small',
    'batch_embed': 100,
    'batch_insert': 200,
    'sents_per_chunk': 15,
    'sent_overlap': 3,
    'max_tokens': 1500,
    'min_tokens': 100
}

enc = tiktoken.get_encoding("cl100k_base")

def enhanced_clean_text(text: str) -> str:
    """Enhanced text cleaning with nutrition-specific fixes"""
    if not text:
        return ""
    
    def fix_broken_words(match):
        return match.group(0).replace(' ', '')
    
    text = re.sub(r'\b(?:[a-zA-Z] )+[a-zA-Z]\b', fix_broken_words, text)
    text = re.sub(r'\b([a-zA-Z]{1,3}) ([a-zA-Z]{2,})\b', r'\1\2', text)
    text = re.sub(r'\b([a-zA-Z]{2,}) ([a-zA-Z]{1,3})\b', r'\1\2', text)
    text = re.sub(r'(\w+)-\s*\n\s*(\w+)', r'\1\2', text)
    
    # Basic cleanup
    text = text.replace('\r', ' ')
    text = re.sub(r'\s*\n\s*', ' ', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\s+([.!?,;:])', r'\1', text)
    text = re.sub(r'([.!?,;:])\s+', r'\1 ', text)
    
    return text.strip()

def split_sentences(text: str) -> list:
    """Split text into sentences"""
    # Protect common abbreviations
    text = re.sub(r'(?<!\w)([Dd]r|[Mm]r|[Mm]rs|[Mm]s|[Pp]rof|[Vv]ol|[Nn]o|[Ff]ig|[Aa]pprox)\.', 
                  r'\1<abbr>', text)
    
    sents = re.split(r'(?<=[.!?])\s+', text.strip())
    sents = [s.replace('<abbr>', '.') for s in sents]
    
    return [s.strip() for s in sents if s.strip() and len(s.strip()) > 10]

def chunk_by_sentences(text: str, config: dict) -> list:
    """Chunk text by sentences"""
    if not text.strip():
        return []
    
    sents = split_sentences(text)
    if not sents:
        return []
    
    chunks = []
    i = 0
    step = max(1, config['sents_per_chunk'] - config['sent_overlap'])
    
    while i < len(sents):
        piece = sents[i:i + config['sents_per_chunk']]
        chunk = " ".join(piece)
        
        token_count = len(enc.encode(chunk))
        while config['max_tokens'] and token_count > config['max_tokens'] and len(piece) > 1:
            piece = piece[:-1]
            chunk = " ".join(piece)
            token_count = len(enc.encode(chunk))
        
        if token_count >= config['min_tokens']:
            chunks.append(chunk)
        
        i += step
    
    return chunks

def extract_pdf_pages(pdf_path: str) -> list:
    """Extract and clean text from PDF pages"""
    pages = []
    
    try:
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            total_pages = len(reader.pages)
            
            for page_num in range(total_pages):
                try:
                    text = reader.pages[page_num].extract_text() or ""
                    cleaned_text = enhanced_clean_text(text)
                    pages.append((page_num + 1, cleaned_text))
                except Exception as e:
                    print(f"Warning: Error processing page {page_num + 1}: {e}")
                    pages.append((page_num + 1, ""))
                    
    except Exception as e:
        print(f"Error reading PDF: {e}")
    
    return pages

def validate_environment() -> bool:
    """Validate required environment variables"""
    required = ["SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY", "OPENAI_API_KEY"]
    missing = [var for var in required if not os.getenv(var)]
    
    if missing:
        print("❌ Missing environment variables:")
        for var in missing:
            print(f"   - {var}")
        return False
    
    return True

def main():
    parser = argparse.ArgumentParser(description="Basic PDF ingestion for Nutritional RAG")
    parser.add_argument("--pdf", default=DEFAULT_CONFIG['pdf_path'], 
                       help=f"PDF file path (default: {DEFAULT_CONFIG['pdf_path']})")
    parser.add_argument("--doc-id", default=DEFAULT_CONFIG['doc_id'],
                       help=f"Document ID (default: {DEFAULT_CONFIG['doc_id']})")
    parser.add_argument("--clear-existing", action="store_true",
                       help="Clear existing data before ingestion")
    parser.add_argument("--pages", help="Specific pages to process (e.g., '1-10,15,20-25')")
    
    args = parser.parse_args()
    config = DEFAULT_CONFIG.copy()
    config.update({
        'pdf_path': args.pdf,
        'doc_id': args.doc_id
    })
    
    print("\n" + "="*60)
    print("📚 Nutritional RAG - Basic Text Ingestion")
    print("="*60)
    
    if not validate_environment():
        return
    
    if not os.path.exists(config['pdf_path']):
        print(f"❌ PDF not found: {config['pdf_path']}")
        return
    
    # Initialize clients
    supabase_client = create_client(
        os.getenv("SUPABASE_URL"),
        os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    )
    openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    
    # Clear existing data
    if args.clear_existing:
        print(f"🧹 Clearing existing chunks for doc_id: {config['doc_id']}")
        try:
            supabase_client.table("chunks").delete().eq("doc_id", config['doc_id']).execute()
            print("✓ Cleared existing data")
        except Exception as e:
            print(f"⚠️  Could not clear data: {e}")
    
    # Extract pages
    print("📄 Extracting text...")
    all_pages = extract_pdf_pages(config['pdf_path'])
    
    # Filter pages if specified
    if args.pages:
        pages_to_process = []
        for part in args.pages.split(','):
            if '-' in part:
                start, end = map(int, part.split('-'))
                pages_to_process.extend(range(start, end + 1))
            else:
                pages_to_process.append(int(part))
        pages = [(p, t) for p, t in all_pages if p in pages_to_process]
        print(f"Processing {len(pages)} specific pages")
    else:
        pages = all_pages
    
    if not pages:
        print("❌ No pages to process")
        return
    
    # Create chunks
    print("✂️  Creating text chunks...")
    chunks, metadata = [], []
    
    for page_num, text in tqdm(pages, desc="Processing"):
        if text.strip():
            page_chunks = chunk_by_sentences(text, config)
            for chunk in page_chunks:
                chunks.append(chunk)
                metadata.append({
                    'page': page_num,
                    'source': Path(config['pdf_path']).name,
                    'type': 'text',
                    'chunk_strategy': 'sentences',
                    'doc_id': config['doc_id']
                })
    
    print(f"✓ Created {len(chunks)} text chunks")
    
    if not chunks:
        print("❌ No chunks created")
        return
    
    # Generate embeddings
    print("🔢 Generating embeddings...")
    embeddings = []
    
    for i in tqdm(range(0, len(chunks), config['batch_embed']), desc="Embedding"):
        batch = chunks[i:i + config['batch_embed']]
        try:
            response = openai_client.embeddings.create(
                model=config['embed_model'],
                input=batch
            )
            embeddings.extend([d.embedding for d in response.data])
        except Exception as e:
            print(f"❌ Error embedding batch {i}: {e}")
            embeddings.extend([[] for _ in batch])
    
    # Prepare and upload
    print("📦 Preparing data...")
    rows = []
    
    for idx in range(len(chunks)):
        if idx < len(embeddings) and embeddings[idx]:
            rows.append({
                'id': str(uuid.uuid4()),
                'doc_id': config['doc_id'],
                'chunk_index': idx,
                'content': chunks[idx],
                'metadata': metadata[idx],
                'embedding': embeddings[idx]
            })
    
    print(f"⬆️  Uploading {len(rows)} chunks...")
    successful = 0
    
    for j in tqdm(range(0, len(rows), config['batch_insert']), desc="Uploading"):
        batch = rows[j:j + config['batch_insert']]
        try:
            supabase_client.table("chunks").insert(batch).execute()
            successful += len(batch)
        except Exception as e:
            print(f"❌ Error uploading batch {j}: {e}")
    
    # Summary
    print("\n" + "="*60)
    print("📊 INGESTION COMPLETE")
    print("="*60)
    print(f"📄 PDF: {config['pdf_path']}")
    print(f"🆔 Doc ID: {config['doc_id']}")
    print(f"📑 Pages: {len(pages)}")
    print(f"✂️  Chunks: {len(chunks)}")
    print(f"✅ Uploaded: {successful}")
    print(f"🧠 Model: {config['embed_model']}")
    print("\n🎉 Run: streamlit run app.py")
    print("="*60)

if __name__ == "__main__":
    main()