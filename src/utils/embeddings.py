import os
from typing import List, Union
from openai import OpenAI
from sentence_transformers import SentenceTransformer
import numpy as np
from dotenv import load_dotenv

load_dotenv()

class EmbeddingGenerator:
    def __init__(self, use_local: bool = False):
        self.use_local = use_local or os.getenv("USE_LOCAL_EMBEDDINGS", "false").lower() == "true"
        
        if not self.use_local:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not found in environment variables")
            self.client = OpenAI(api_key=api_key)
            self.model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
        else:
            local_model = os.getenv("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
            self.model = SentenceTransformer(local_model)
            print(f"✓ Using local embedding model: {local_model}")
    
    def generate(self, text: Union[str, List[str]]) -> List[List[float]]:
        """Generate embeddings for text"""
        if isinstance(text, str):
            text = [text]
        
        if not self.use_local:
            # Use OpenAI embeddings
            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=text
                )
                return [data.embedding for data in response.data]
            except Exception as e:
                raise Exception(f"OpenAI embedding generation failed: {e}")
        else:
            # Use local model embeddings
            try:
                embeddings = self.model.encode(text, convert_to_numpy=True)
                return embeddings.tolist()
            except Exception as e:
                raise Exception(f"Local embedding generation failed: {e}")
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings"""
        if not self.use_local:
            # OpenAI embedding dimensions
            model_dimensions = {
                "text-embedding-3-small": 1536,
                "text-embedding-3-large": 3072,
                "text-embedding-ada-002": 1536
            }
            return model_dimensions.get(self.model, 1536)
        else:
            return self.model.get_sentence_embedding_dimension()
    
    def batch_generate(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        """Generate embeddings in batches for large datasets"""
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = self.generate(batch)
            all_embeddings.extend(batch_embeddings)
        
        return all_embeddings