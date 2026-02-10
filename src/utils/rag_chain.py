from typing import Dict, List, Any
from openai import OpenAI
import os
from .embeddings import EmbeddingGenerator
from .database import DatabaseManager
from dotenv import load_dotenv

load_dotenv()

class RAGChain:
    def __init__(self):
        self.embedding_generator = EmbeddingGenerator()
        self.database = DatabaseManager()
        
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found")
        
        self.openai_client = OpenAI(api_key=api_key)
        self.model = os.getenv("VISION_MODEL", "gpt-4o")
        self.temperature = float(os.getenv("TEMPERATURE", "0.2"))
        self.max_chunks = int(os.getenv("MAX_CHUNKS", "5"))
        self.min_similarity = float(os.getenv("MIN_SIMILARITY", "0.7"))
    
    def search_context(self, query: str, match_count: int = None) -> List[Dict]:
        """Search for relevant context based on query"""
        # Generate embedding for query
        query_embedding = self.embedding_generator.generate(query)[0]
        
        # Use configured match count or default
        match_count = match_count or self.max_chunks
        
        # Search in database
        chunks = self.database.search_documents(
            query_embedding=query_embedding,
            match_count=match_count,
            filter_metadata={'source': 'human-nutrition-text.pdf'},
            similarity_threshold=self.min_similarity
        )
        
        return chunks
    
    def generate_answer(self, question: str, context_chunks: List[Dict]) -> Dict:
        """Generate answer using GPT with retrieved context"""
        if not context_chunks:
            return {
                "answer": "I couldn't find relevant information in the nutrition textbook to answer this question. Please try asking about human nutrition topics covered in the textbook.",
                "sources": []
            }
        
        # Separate text and image sources
        text_sources = [c for c in context_chunks if c.get('metadata', {}).get('type') == 'text']
        image_sources = [c for c in context_chunks if c.get('metadata', {}).get('type') == 'image']
        
        # Build context with citations
        context_parts = []
        
        # Add text sources
        for i, chunk in enumerate(text_sources):
            page = chunk.get('metadata', {}).get('page', 'N/A')
            content = chunk.get('content', '')
            context_parts.append(f"[Text {i+1}] (Page {page}) {content}")
        
        # Add image sources
        for j, img in enumerate(image_sources):
            page = img.get('metadata', {}).get('page', 'N/A')
            description = img.get('content', 'Image from nutrition textbook')
            context_parts.append(f"[Image {j+1}] (Page {page}) {description}")
        
        context = "\n\n".join(context_parts)
        
        # Determine if we should use vision model
        use_vision_model = len(image_sources) > 0
        
        # Generate answer
        messages = [
            {
                "role": "system",
                "content": """You are a strict RAG assistant for human nutrition. 
                Answer ONLY using the provided context from the nutrition textbook.
                
                Rules:
                1. Base your answer ONLY on the context provided
                2. Cite sources using [Text 1], [Image 2] format with page numbers
                3. Mention when information comes from images/diagrams
                4. If context doesn't contain answer, say so
                5. Keep answers concise and informative
                6. Include page references like (p. 12)"""
            },
            {
                "role": "user", 
                "content": f"""QUESTION: {question}
                
                CONTEXT FROM NUTRITION TEXTBOOK (text and images):
                {context}
                
                Please provide a helpful answer based only on the context above.
                {"Note: Some context comes from image descriptions." if image_sources else ""}"""
            }
        ]
        
        completion = self.openai_client.chat.completions.create(
            model=self.model if use_vision_model else "gpt-4o-mini",
            temperature=self.temperature,
            messages=messages,
            max_tokens=1500
        )
        
        answer = completion.choices[0].message.content
        
        return {
            "answer": answer,
            "sources": context_chunks,
            "text_count": len(text_sources),
            "image_count": len(image_sources)
        }
    
    def ask_question(self, question: str) -> Dict:
        """Complete RAG pipeline for answering questions"""
        # Step 1: Retrieve relevant context
        chunks = self.search_context(question)
        
        # Step 2: Generate answer
        result = self.generate_answer(question, chunks)
        
        return result
    
    def get_stats(self) -> Dict:
        """Get RAG system statistics"""
        total_chunks = self.database.get_chunk_count()
        text_chunks = len(self.database.get_chunks_by_type('text'))
        image_chunks = len(self.database.get_chunks_by_type('image'))
        
        return {
            "total_chunks": total_chunks,
            "text_chunks": text_chunks,
            "image_chunks": image_chunks,
            "embedding_dimension": self.embedding_generator.get_embedding_dimension(),
            "model": self.model,
            "use_local_embeddings": self.embedding_generator.use_local
        }