# # ingest_with_images.py
# import os, re, io, base64
# import PyPDF2
# import tiktoken
# from supabase import create_client, Client
# from openai import OpenAI
# from tqdm import tqdm
# from dotenv import load_dotenv, find_dotenv
# from PIL import Image

# # Try to import pdf2image, if not available we'll skip images
# try:
#     from pdf2image import convert_from_path
#     PDF2IMAGE_AVAILABLE = True
# except ImportError:
#     PDF2IMAGE_AVAILABLE = False
#     print("pdf2image not available. Install with: pip install pdf2image")

# # --- Load environment
# load_dotenv(find_dotenv(usecwd=True))

# SUPABASE_URL = os.environ.get("SUPABASE_URL")
# SUPABASE_SERVICE_ROLE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
# OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

# # --- Config
# PDF_PATH = "human-nutrition-text.pdf"
# DOC_ID = "nutrition-v1"
# EMBED_MODEL = "text-embedding-3-small"
# VISION_MODEL = "gpt-4o"  # for image analysis and description
# BATCH_EMBED = 100
# BATCH_INSERT = 200

# # Improved chunking params - larger chunks with overlap
# SENTS_PER_CHUNK = 15  # Reduced for better context
# SENT_OVERLAP = 3      # Increased overlap
# MAX_TOKENS = 1500     # Slightly increased
# MIN_TOKENS = 100      # Increased minimum

# # Image processing params
# MIN_IMAGE_SIZE = 50
# MAX_IMAGE_SIZE = 1024
# IMAGE_QUALITY = 85

# enc = tiktoken.get_encoding("cl100k_base")

# def enhanced_clean_text(text: str) -> str:
#     """
#     Comprehensive text cleaning for PDF extraction issues
#     Fixes spacing problems, hyphenation, and formatting artifacts
#     """
#     if not text:
#         return ""
    
#     # Step 1: Fix the main spacing issue - remove spaces between letters in words
#     def fix_broken_words(match):
#         word = match.group(0)
#         # Remove spaces between letters but keep legitimate word separators
#         return word.replace(' ', '')
    
#     # Pattern to find words broken by spaces (letter-space-letter patterns)
#     # This handles cases like "c arboh ydrates" -> "carbohydrates"
#     text = re.sub(r'\b(?:[a-zA-Z] )+[a-zA-Z]\b', fix_broken_words, text)
    
#     # Step 2: Fix specific common patterns
#     # Fix 2-3 letter fragments commonly broken
#     text = re.sub(r'\b([a-zA-Z]{1,3}) ([a-zA-Z]{2,})\b', r'\1\2', text)
#     text = re.sub(r'\b([a-zA-Z]{2,}) ([a-zA-Z]{1,3})\b', r'\1\2', text)
    
#     # Step 3: Handle hyphenation across lines
#     text = re.sub(r'(\w+)-\s*\n\s*(\w+)', r'\1\2', text)
    
#     # Step 4: Fix common OCR errors in nutrition terms
#     nutrition_corrections = {
#         r'\b([Pp])ellagra\b': r'\1ellagra',
#         r'\b([Ss])ubstan tial\b': r'\1ubstantial',
#         r'\b([Bb])enef it\b': r'\1enefit',
#         r'\b([Cc])ategoriz edas\b': r'\1ategorized as',
#         r'\b([Ww])ater-soluble\b': r'\1ater-soluble',
#         r'\b([Mm])icronutrients\b': r'\1icronutrients',
#         r'\b([Rr])ecommenda tions\b': r'\1ecommendations',
#         r'\b([Ii])nterna tional\b': r'\1nternational',
#         r'\b([Bb])roadc asting\b': r'\1roadcasting',
#         r'\b([Dd])ietar y\b': r'\1ietary',
#         r'\b([Ff])iber\b': r'\1iber',  # Common error in your results
#         r'\b([Aa])mylase\b': r'\1mylase',
#         r'\b([Pp])rotein\b': r'\1rotein',
#         r'\b([Vv])itamins\b': r'\1itamins',
#         r'\b([Mm])inerals\b': r'\1inerals',
#     }
    
#     for pattern, replacement in nutrition_corrections.items():
#         text = re.sub(pattern, replacement, text)
    
#     # Step 5: Basic cleanup
#     text = text.replace('\r', ' ')
#     text = re.sub(r'\s*\n\s*', ' ', text)  # Normalize line breaks
#     text = re.sub(r'[ \t]+', ' ', text)     # Multiple spaces to single
#     text = re.sub(r'\s+\.', '.', text)      # Fix space before punctuation
#     text = re.sub(r'\s+,', ',', text)       # Fix space before comma
#     text = re.sub(r'\s+;', ';', text)       # Fix space before semicolon
    
#     # Step 6: Remove extra spaces around punctuation
#     text = re.sub(r'\s+([.!?,;:])', r'\1', text)
#     text = re.sub(r'([.!?,;:])\s+', r'\1 ', text)
    
#     # Step 7: Final cleanup
#     text = text.strip()
#     text = re.sub(r' +', ' ', text)  # Ensure single spaces
    
#     return text

# def split_sentences(text: str) -> list:
#     """Split text into sentences with improved handling for abbreviations"""
#     # Handle common abbreviations that shouldn't split sentences
#     text = re.sub(r'(?<!\w)([Dd]r|[Mm]r|[Mm]rs|[Mm]s|[Pp]rof|[Dd]ept|[Vv]ol|[Nn]o|[Ff]ig|[Aa]pprox)\.', r'\1<abbr>', text)
    
#     # Split sentences
#     sents = re.split(r'(?<=[.!?])\s+', text.strip())
    
#     # Restore abbreviations
#     sents = [s.replace('<abbr>', '.') for s in sents]
    
#     return [s.strip() for s in sents if s.strip() and len(s.strip()) > 10]  # Filter very short fragments

# def chunk_page_by_sentences(text: str,
#                           sents_per_chunk: int = SENTS_PER_CHUNK,
#                           overlap: int = SENT_OVERLAP,
#                           max_tokens: int = MAX_TOKENS,
#                           min_tokens: int = MIN_TOKENS):
#     """Chunk text by sentences with overlap and improved context preservation"""
#     if not text or not text.strip():
#         return []
        
#     sents = split_sentences(text)
#     if not sents:
#         return []
        
#     chunks = []
#     i = 0
#     step = max(1, sents_per_chunk - overlap)
    
#     while i < len(sents):
#         piece = sents[i:i + sents_per_chunk]
#         if not piece:
#             break
            
#         chunk = " ".join(piece)

#         # enforce token ceiling
#         ids = enc.encode(chunk)
#         while max_tokens and len(ids) > max_tokens and len(piece) > 1:
#             piece = piece[:-1]
#             chunk = " ".join(piece)
#             ids = enc.encode(chunk)
            
#         # Check minimum token requirement
#         if len(ids) >= min_tokens:
#             chunks.append(chunk)
            
#         i += step
        
#     return chunks

# def process_image(img, max_size=MAX_IMAGE_SIZE):
#     """Process PIL image: resize if needed and convert to base64"""
#     try:
#         # Convert to RGB if necessary
#         if img.mode in ('RGBA', 'LA', 'P'):
#             img = img.convert('RGB')

#         # Check minimum size
#         if img.width < MIN_IMAGE_SIZE or img.height < MIN_IMAGE_SIZE:
#             return None

#         # Resize if too large
#         if img.width > max_size or img.height > max_size:
#             ratio = min(max_size/img.width, max_size/img.height)
#             new_size = (int(img.width * ratio), int(img.height * ratio))
#             img = img.resize(new_size, Image.Resampling.LANCZOS)

#         # Convert to base64
#         buffer = io.BytesIO()
#         img.save(buffer, format='JPEG', quality=IMAGE_QUALITY)
#         img_b64 = base64.b64encode(buffer.getvalue()).decode()

#         return img_b64, img.width, img.height

#     except Exception as e:
#         print(f"Error processing image: {e}")
#         return None

# def extract_images_from_pdf(path: str):
#     """Extract images from PDF using pdf2image"""
#     if not PDF2IMAGE_AVAILABLE:
#         print("pdf2image not available. Skipping image extraction.")
#         return []
    
#     try:
#         print("Converting PDF pages to images...")
#         # Convert PDF to images (one image per page)
#         images = convert_from_path(path, dpi=150)  # Lower DPI for faster processing
        
#         extracted_images = []
#         for page_num, img in enumerate(images):
#             processed = process_image(img)
#             if processed:
#                 img_b64, width, height = processed
#                 extracted_images.append({
#                     'page': page_num + 1,
#                     'data': img_b64,
#                     'width': width,
#                     'height': height,
#                     'type': 'page_image'
#                 })
#                 print(f"✓ Extracted image from page {page_num + 1} ({width}x{height})")
        
#         return extracted_images
        
#     except Exception as e:
#         print(f"Error extracting images with pdf2image: {e}")
#         return []

# def pdf_pages_with_images(path: str):
#     """Extract text and images from PDF"""
#     # Extract text using PyPDF2
#     with open(path, 'rb') as file:
#         reader = PyPDF2.PdfReader(file)
#         for i in range(len(reader.pages)):
#             text = reader.pages[i].extract_text() or ""
#             cleaned_text = enhanced_clean_text(text)
#             yield (i + 1, cleaned_text)

# def get_image_description(client, image_b64):
#     """Get description of image using GPT-4 Vision with nutrition-specific prompting"""
#     try:
#         response = client.chat.completions.create(
#             model=VISION_MODEL,
#             messages=[
#                 {
#                     "role": "user",
#                     "content": [
#                         {
#                             "type": "text", 
#                             "text": """Analyze this image from a nutrition textbook and provide a detailed description. Focus on:

# 1. If it's a diagram/chart: describe the data, labels, axes, and key findings
# 2. If it's a table: describe the columns, rows, and significant data points
# 3. If it's an illustration: describe the anatomical parts, processes, or concepts shown
# 4. Key nutritional or health information presented
# 5. Any text labels, captions, or annotations

# Be thorough and include specific details about nutrients, biological processes, health recommendations, or scientific data that would be relevant for search and retrieval."""
#                         },
#                         {
#                             "type": "image_url",
#                             "image_url": {
#                                 "url": f"data:image/jpeg;base64,{image_b64}"
#                             }
#                         }
#                     ]
#                 }
#             ],
#             max_tokens=800  # Increased for more detailed descriptions
#         )
#         return response.choices[0].message.content
#     except Exception as e:
#         print(f"Error getting image description: {e}")
#         return "Image description unavailable"

# def create_hybrid_chunks(text: str, page_num: int):
#     """Create multiple chunking strategies for better retrieval"""
#     chunks = []
    
#     # Strategy 1: Sentence-based chunks (original method)
#     sentence_chunks = chunk_page_by_sentences(text)
#     for chunk in sentence_chunks:
#         chunks.append({
#             'content': chunk,
#             'type': 'text',
#             'chunk_strategy': 'sentences'
#         })
    
#     # Strategy 2: Paragraph-based chunks (for better context)
#     paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
#     for para in paragraphs:
#         if len(enc.encode(para)) >= MIN_TOKENS and len(enc.encode(para)) <= MAX_TOKENS:
#             chunks.append({
#                 'content': para,
#                 'type': 'text', 
#                 'chunk_strategy': 'paragraph'
#             })
    
#     # Strategy 3: Section-based chunks (for larger context)
#     # Look for section headers (all caps or numbered sections)
#     section_pattern = r'(?:^|\n)([A-Z][A-Z\s]{5,}|(?:\d+\.)+\s+.+?)(?=\n|$)'
#     sections = re.split(section_pattern, text)
    
#     if len(sections) > 1:
#         for i in range(1, len(sections), 2):
#             if i + 1 < len(sections):
#                 section_content = sections[i] + "\n" + sections[i + 1]
#                 if len(enc.encode(section_content)) <= MAX_TOKENS * 1.5:  # Slightly larger for sections
#                     chunks.append({
#                         'content': section_content,
#                         'type': 'text',
#                         'chunk_strategy': 'section'
#                     })
    
#     # Add page metadata to all chunks
#     for chunk in chunks:
#         chunk['page'] = page_num
    
#     return chunks

# def main():
#     # Check if PDF exists
#     if not os.path.exists(PDF_PATH):
#         print(f"Error: PDF file '{PDF_PATH}' not found!")
#         return

#     # Initialize clients
#     print("Initializing clients...")
#     sb = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)
#     client = OpenAI(api_key=OPENAI_API_KEY)

#     # Optional: keep the table clean for this document
#     print("Cleaning existing chunks...")
#     sb.table("chunks").delete().eq("doc_id", DOC_ID).execute()

#     # Extract images first (this can take time)
#     print("Extracting images from PDF...")
#     extracted_images = extract_images_from_pdf(PDF_PATH)
    
#     print("Extracting text from PDF...")
#     pages = list(pdf_pages_with_images(PDF_PATH))

#     # Build chunks with multiple strategies
#     inputs, metas = [], []
#     total_images = 0
    
#     print("Processing text chunks with hybrid strategy...")
#     for page_num, text in tqdm(pages, desc="Page Processing"):
#         if text and text.strip():
#             hybrid_chunks = create_hybrid_chunks(text, page_num)
#             for chunk_data in hybrid_chunks:
#                 inputs.append(chunk_data['content'])
#                 metas.append({
#                     "page": chunk_data['page'],
#                     "source": PDF_PATH,
#                     "type": "text",
#                     "chunk_strategy": chunk_data['chunk_strategy']
#                 })
    
#     # Process images
#     if extracted_images:
#         print("Processing images with GPT-4 Vision...")
#         for img_data in tqdm(extracted_images, desc="Image Analysis"):
#             print(f"Analyzing image from page {img_data['page']}...")
#             description = get_image_description(client, img_data['data'])
            
#             # Use description as the "content" for embedding
#             inputs.append(description)
#             metas.append({
#                 "page": img_data['page'],
#                 "source": PDF_PATH,
#                 "type": "image",
#                 "image_type": img_data['type'],
#                 "width": img_data['width'],
#                 "height": img_data['height'],
#                 "chunk_strategy": "image"
#             })
#             total_images += 1
    
#     print(f"✓ Built {len(inputs)} total chunks ({len(inputs) - total_images} text, {total_images} images)")

#     if not inputs:
#         print(" No chunks were created.")
#         return

#     # Generate embeddings
#     vectors = []
#     print("Generating embeddings...")
#     for i in tqdm(range(0, len(inputs), BATCH_EMBED), desc="Embedding"):
#         batch = inputs[i:i + BATCH_EMBED]
#         try:
#             resp = client.embeddings.create(model=EMBED_MODEL, input=batch)
#             vectors.extend([d.embedding for d in resp.data])
#         except Exception as e:
#             print(f"Error generating embeddings for batch {i}: {e}")

#     if len(vectors) != len(inputs):
#         print(f"Embedding mismatch")
#         return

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
#         try:
#             sb.table("chunks").insert(rows[j:j+BATCH_INSERT]).execute()
#         except Exception as e:
#             print(f"Error uploading batch {j}: {e}")

#     print(f"Done! Inserted {len(rows)} chunks for doc_id={DOC_ID}")
#     if total_images > 0:
#         print(f"Includes {total_images} analyzed images")
#     print(f"Chunk strategies used: sentences, paragraphs, sections, images")

# if __name__ == "__main__":
#     main()