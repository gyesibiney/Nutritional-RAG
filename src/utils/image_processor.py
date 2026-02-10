"""
Image processing utilities for RAG system
"""
import os
import io
import base64
from typing import Optional, Tuple, Dict, List
from PIL import Image

# Try to import pdf2image
try:
    from pdf2image import convert_from_path
    PDF2IMAGE_AVAILABLE = True
except ImportError:
    PDF2IMAGE_AVAILABLE = False

class ImageProcessor:
    def __init__(self, 
                 min_size: int = 50,
                 max_size: int = 1024,
                 quality: int = 85,
                 dpi: int = 150):
        """
        Initialize image processor
        
        Args:
            min_size: Minimum image dimension (pixels)
            max_size: Maximum image dimension (pixels)
            quality: JPEG quality (1-100)
            dpi: DPI for PDF conversion
        """
        self.min_size = min_size
        self.max_size = max_size
        self.quality = quality
        self.dpi = dpi
        
    def process_image(self, img: Image.Image, max_size: Optional[int] = None) -> Optional[Tuple[str, int, int]]:
        """
        Process PIL image: resize if needed and convert to base64
        
        Returns:
            Tuple of (base64_string, width, height) or None if failed
        """
        try:
            # Convert to RGB if necessary
            if img.mode in ('RGBA', 'LA', 'P'):
                img = img.convert('RGB')
            
            # Check minimum size
            if img.width < self.min_size or img.height < self.min_size:
                return None
            
            # Use instance max_size if not provided
            target_size = max_size or self.max_size
            
            # Resize if too large
            if img.width > target_size or img.height > target_size:
                ratio = min(target_size / img.width, target_size / img.height)
                new_size = (int(img.width * ratio), int(img.height * ratio))
                img = img.resize(new_size, Image.Resampling.LANCZOS)
            
            # Convert to base64
            buffer = io.BytesIO()
            img.save(buffer, format='JPEG', quality=self.quality)
            img_b64 = base64.b64encode(buffer.getvalue()).decode()
            
            return img_b64, img.width, img.height
            
        except Exception as e:
            print(f"Error processing image: {e}")
            return None
    
    def extract_images_from_pdf(self, pdf_path: str, pages: Optional[List[int]] = None) -> List[Dict]:
        """
        Extract images from PDF using pdf2image
        
        Args:
            pdf_path: Path to PDF file
            pages: List of page numbers to extract (1-indexed)
            
        Returns:
            List of image dictionaries with keys: page, data (base64), width, height, type
        """
        if not PDF2IMAGE_AVAILABLE:
            print("pdf2image not available. Install with: pip install pdf2image")
            return []
        
        if not os.path.exists(pdf_path):
            print(f"PDF file not found: {pdf_path}")
            return []
        
        try:
            print(f"Converting PDF to images (DPI: {self.dpi})...")
            
            # Convert specific pages or all pages
            if pages:
                # Convert 1-indexed to 0-indexed
                page_indices = [p-1 for p in pages]
                images = convert_from_path(pdf_path, dpi=self.dpi, 
                                          first_page=min(pages), last_page=max(pages))
                images = [images[i] for i in page_indices if i < len(images)]
                extracted_pages = [pages[i] for i in range(len(page_indices)) if i < len(images)]
            else:
                images = convert_from_path(pdf_path, dpi=self.dpi)
                extracted_pages = list(range(1, len(images) + 1))
            
            extracted_images = []
            for idx, img in enumerate(images):
                processed = self.process_image(img)
                if processed:
                    img_b64, width, height = processed
                    page_num = extracted_pages[idx]
                    
                    extracted_images.append({
                        'page': page_num,
                        'data': img_b64,
                        'width': width,
                        'height': height,
                        'type': 'page_image',
                        'format': 'JPEG'
                    })
                    print(f"✓ Extracted image from page {page_num} ({width}x{height})")
            
            return extracted_images
            
        except Exception as e:
            print(f"Error extracting images with pdf2image: {e}")
            return []