import os
from typing import List, Dict, Any, Optional
import supabase
from dotenv import load_dotenv

load_dotenv()

class DatabaseManager:
    def __init__(self):
        self.supabase_url = os.getenv("SUPABASE_URL")
        self.supabase_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
        self.client = None
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize Supabase client"""
        try:
            if not self.supabase_url or not self.supabase_key:
                raise ValueError("Missing Supabase credentials")
            
            self.client = supabase.create_client(
                self.supabase_url, 
                self.supabase_key
            )
            print("✓ Supabase client initialized successfully")
        except Exception as e:
            raise Exception(f"Failed to initialize Supabase client: {e}")
    
    def search_documents(
        self, 
        query_embedding: List[float], 
        match_count: int = 5,
        filter_metadata: Optional[Dict] = None,
        similarity_threshold: float = 0.7
    ) -> List[Dict]:
        """Search for relevant documents using vector similarity"""
        if not self.client:
            raise Exception("Supabase client not initialized")
        
        try:
            result = self.client.rpc(
                'match_documents',
                {
                    'query_embedding': query_embedding,
                    'match_count': match_count,
                    'filter': filter_metadata or {}
                }
            ).execute()
            
            # Filter by similarity threshold
            filtered_results = [
                item for item in result.data 
                if item.get('similarity', 0) >= similarity_threshold
            ]
            
            return filtered_results
        except Exception as e:
            raise Exception(f"Search failed: {e}")
    
    def get_chunk_count(self, doc_id: Optional[str] = None) -> int:
        """Get total number of chunks in database"""
        try:
            query = self.client.from_('chunks').select('id', count='exact')
            if doc_id:
                query = query.eq('doc_id', doc_id)
            
            result = query.limit(1).execute()
            return result.count if hasattr(result, 'count') else len(result.data)
        except Exception as e:
            print(f"Error counting chunks: {e}")
            return 0
    
    def get_chunks_by_type(self, chunk_type: str = 'text') -> List[Dict]:
        """Get chunks by type (text/image)"""
        try:
            result = self.client.from_('chunks').select('*').eq(
                'metadata->>type', chunk_type
            ).execute()
            return result.data
        except Exception as e:
            print(f"Error getting chunks by type: {e}")
            return []
    
    def delete_document_chunks(self, doc_id: str) -> bool:
        """Delete all chunks for a specific document"""
        try:
            self.client.table("chunks").delete().eq("doc_id", doc_id).execute()
            print(f"✓ Deleted chunks for document: {doc_id}")
            return True
        except Exception as e:
            print(f"Error deleting chunks: {e}")
            return False