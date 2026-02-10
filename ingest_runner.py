#!/usr/bin/env python3
"""
Unified ingestion runner for Nutritional RAG
"""
import argparse
import subprocess
import sys
import os
from dotenv import load_dotenv

load_dotenv()

def main():
    parser = argparse.ArgumentParser(
        description="Nutritional RAG Ingestion Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --mode text              # Text only ingestion
  %(prog)s --mode hybrid            # Text + images (default)
  %(prog)s --pdf mybook.pdf         # Use different PDF
  %(prog)s --pages "1-50" --clear   # Clear and process first 50 pages
  %(prog)s --list-modes             # List available modes
        """
    )
    
    parser.add_argument(
        "--mode",
        choices=["text", "images", "hybrid"],
        default="hybrid",
        help="Ingestion mode: text-only, images-only, or hybrid"
    )
    parser.add_argument(
        "--pdf",
        default=os.getenv("DEFAULT_PDF", "human-nutrition-text.pdf"),
        help="Path to PDF file"
    )
    parser.add_argument(
        "--doc-id",
        default=os.getenv("DEFAULT_DOC_ID", "nutrition-v1"),
        help="Document ID for the database"
    )
    parser.add_argument(
        "--pages",
        help="Specific pages to process (e.g., '1-10,15,20-25')"
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear existing data before ingestion"
    )
    parser.add_argument(
        "--list-modes",
        action="store_true",
        help="List available ingestion modes and exit"
    )
    
    args = parser.parse_args()
    
    if args.list_modes:
        print("Available ingestion modes:")
        print("  text    - Text-only ingestion (fast, basic)")
        print("  images  - Text + image processing (requires pdf2image)")
        print("  hybrid  - Full hybrid ingestion with images (recommended)")
        return
    
    print(f"\n{'='*60}")
    print(f"🚀 Nutritional RAG - {args.mode.upper()} Ingestion Mode")
    print(f"{'='*60}")
    
    # Check environment
    required_vars = ["SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY", "OPENAI_API_KEY"]
    missing = [var for var in required_vars if not os.getenv(var)]
    
    if missing:
        print("❌ Missing environment variables:")
        for var in missing:
            print(f"   - {var}")
        print("\nPlease set these in your .env file")
        return
    
    # Check PDF exists
    if not os.path.exists(args.pdf):
        print(f"❌ PDF file not found: {args.pdf}")
        print(f"   Please place your PDF in the project directory")
        return
    
    # Determine which script to run
    if args.mode == "text":
        script = "ingest.py"
        cmd_args = []
    else:
        script = "ingest_img.py"
        cmd_args = []
        if args.mode == "images":
            cmd_args.append("--no-images")
    
    # Build command
    cmd = ["python", script, "--pdf", args.pdf, "--doc-id", args.doc_id]
    
    if args.pages:
        cmd.extend(["--pages", args.pages])
    
    if args.clear:
        cmd.append("--clear-existing")
    
    cmd.extend(cmd_args)
    
    print(f"📄 PDF: {args.pdf}")
    print(f"🆔 Doc ID: {args.doc_id}")
    print(f"📋 Script: {script}")
    if args.pages:
        print(f"📑 Pages: {args.pages}")
    print(f"{'='*60}\n")
    
    # Execute
    try:
        result = subprocess.run(cmd, check=True)
        if result.returncode == 0:
            print(f"\n✅ {args.mode.capitalize()} ingestion completed successfully!")
        else:
            print(f"\n❌ Ingestion failed with exit code {result.returncode}")
            sys.exit(result.returncode)
    except FileNotFoundError:
        print(f"❌ Ingestion script not found: {script}")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"❌ Ingestion failed: {e}")
        sys.exit(e.returncode)

if __name__ == "__main__":
    main()