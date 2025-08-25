
import aiofiles
import fitz  # PyMuPDF
import pandas as pd
from typing import List, Dict, Any, Optional, Union
import uuid
import os
import tempfile
import json
from datetime import datetime
from fastapi import UploadFile
import logging
import asyncio
from concurrent.futures import ThreadPoolExecutor
import psutil

# Configure logging
logger = logging.getLogger(__name__)

class DocumentProcessor:
    """CPU-optimized document processor for Python 3.11"""

    def __init__(self):
        self.supported_types = {
            "application/pdf": self._process_pdf,
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": self._process_excel,
            "application/vnd.ms-excel": self._process_excel,
            "text/csv": self._process_csv,
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document": self._process_docx,
            "text/plain": self._process_text
        }

        # CPU-friendly processing limits
        self.max_file_size_mb = 50
        self.max_pdf_pages = 100  # Limit for CPU processing
        self.max_excel_rows = 10000  # Per sheet
        self.max_table_rows = 500  # Per table for processing

        # Thread pool for CPU-bound tasks
        self.max_workers = min(4, os.cpu_count() or 1)
        self.thread_pool = ThreadPoolExecutor(max_workers=self.max_workers)

        logger.info(f"Document Processor initialized with {self.max_workers} workers for CPU processing")

    async def process_document(self, file: UploadFile, user_id: str, session_id: str) -> str:
        """Process uploaded document with CPU optimization"""

        doc_id = str(uuid.uuid4())

        # Check file size
        file_size_mb = 0
        try:
            content = await file.read()
            file_size_mb = len(content) / (1024 * 1024)
            await file.seek(0)  # Reset file position

            if file_size_mb > self.max_file_size_mb:
                raise ValueError(f"File size ({file_size_mb:.2f}MB) exceeds limit ({self.max_file_size_mb}MB)")

        except Exception as e:
            logger.error(f"Error checking file size: {e}")
            raise ValueError(f"Unable to process file: {e}")

        # Save file temporarily
        temp_path = await self._save_temp_file(file)

        try:
            logger.info(f"Processing {file.filename} ({file_size_mb:.2f}MB) with content type {file.content_type}")

            # Get processor for file type
            processor = self.supported_types.get(file.content_type)
            if not processor:
                raise ValueError(f"Unsupported file type: {file.content_type}")

            # Process document in thread pool to avoid blocking
            start_time = datetime.now()
            content = await asyncio.get_event_loop().run_in_executor(
                self.thread_pool,
                processor,
                temp_path
            )
            processing_time = (datetime.now() - start_time).total_seconds()

            # Create document metadata
            metadata = {
                "doc_id": doc_id,
                "filename": file.filename,
                "file_type": file.content_type,
                "file_size_mb": round(file_size_mb, 2),
                "user_id": user_id,
                "session_id": session_id,
                "upload_time": datetime.now().isoformat(),
                "processing_time_seconds": round(processing_time, 2),
                "processor_version": "cpu_optimized_3.11",
                "content": content
            }

            # Store document
            await self._store_document(metadata)


            logger.info(f"✅ Successfully processed {file.filename} in {processing_time:.2f}s")
            return doc_id

        except Exception as e:
            logger.error(f"❌ Error processing {file.filename}: {e}")
            raise
        finally:
            # Clean up temp file
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    async def _save_temp_file(self, file: UploadFile) -> str:
        """Save uploaded file to temporary location"""
        temp_dir = tempfile.gettempdir()
        temp_path = os.path.join(temp_dir, f"{uuid.uuid4()}_{file.filename}")

        async with aiofiles.open(temp_path, "wb") as temp_file:
            content = await file.read()
            await temp_file.write(content)

        # Reset file position
        await file.seek(0)
        return temp_path

    def _process_pdf(self, file_path: str) -> Dict[str, Any]:
        """Extract text and tables from PDF (CPU-optimized)"""
        try:
            doc = fitz.open(file_path)

            # Limit pages for CPU efficiency
            total_pages = len(doc)
            pages_to_process = min(total_pages, self.max_pdf_pages)

            if total_pages > self.max_pdf_pages:
                logger.warning(f"PDF has {total_pages} pages, processing only first {self.max_pdf_pages}")

            content = {
                "text": "",
                "pages": [],
                "tables": [],
                "metadata": {
                    "page_count": total_pages,
                    "pages_processed": pages_to_process,
                    "title": doc.metadata.get("title", ""),
                    "author": doc.metadata.get("author", ""),
                    "subject": doc.metadata.get("subject", "")
                }
            }

            for page_num in range(pages_to_process):
                try:
                    page = doc.load_page(page_num)

                    # Extract text with error handling
                    page_text = page.get_text()

                    # Clean and process text
                    cleaned_text = self._clean_text(page_text)

                    if cleaned_text.strip():  # Only add non-empty pages
                        content["text"] += cleaned_text + "\n\n"
                        content["pages"].append({
                            "page_number": page_num + 1,
                            "text": cleaned_text,
                            "word_count": len(cleaned_text.split())
                        })

                    # Extract tables with CPU-friendly approach
                    try:
                        tables = page.find_tables()
                        for table_idx, table in enumerate(tables[:3]):  # Max 3 tables per page
                            try:
                                table_data = table.extract()
                                if table_data and len(table_data) > 1:  # Must have header + data
                                    processed_table = self._process_table_data(table_data)
                                    if processed_table:
                                        content["tables"].append({
                                            "page": page_num + 1,
                                            "table_index": table_idx,
                                            **processed_table
                                        })
                            except Exception as table_error:
                                logger.warning(f"Error extracting table {table_idx} from page {page_num + 1}: {table_error}")
                                continue
                    except Exception as tables_error:
                        logger.warning(f"Error finding tables on page {page_num + 1}: {tables_error}")

                except Exception as page_error:
                    logger.warning(f"Error processing page {page_num + 1}: {page_error}")
                    continue

            doc.close()

            # Log processing statistics
            logger.info(f"PDF processed: {pages_to_process} pages, {len(content['tables'])} tables, {len(content['text'].split())} words")

            return content

        except Exception as e:
            logger.error(f"Critical error processing PDF: {e}")
            return {
                "text": f"Error processing PDF: {str(e)}",
                "pages": [],
                "tables": [],
                "metadata": {"error": str(e)}
            }

    def _process_excel(self, file_path: str) -> Dict[str, Any]:
        """Extract data from Excel files (CPU-optimized)"""
        content = {
            "text": "",
            "sheets": [],
            "tables": [],
            "metadata": {}
        }

        try:
            # Read Excel file with CPU-friendly settings
            excel_file = pd.ExcelFile(file_path)
            sheet_names = excel_file.sheet_names[:10]  # Limit sheets processed

            logger.info(f"Processing Excel file with {len(sheet_names)} sheets")

            for sheet_name in sheet_names:
                try:
                    # Read with row limit for CPU efficiency
                    df = pd.read_excel(
                        file_path, 
                        sheet_name=sheet_name,
                        nrows=self.max_excel_rows
                    )

                    if df.empty:
                        continue

                    # Clean column names
                    df.columns = [self._clean_column_name(col) for col in df.columns]

                    # Remove completely empty rows/columns
                    df = df.dropna(how='all').dropna(axis=1, how='all')

                    if df.empty:
                        continue

                    # Convert to text representation
                    sheet_text = f"SHEET: {sheet_name}\n"
                    sheet_text += "=" * 50 + "\n"

                    # Add summary statistics
                    sheet_text += f"Rows: {len(df)}, Columns: {len(df.columns)}\n\n"

                    # Add column headers
                    sheet_text += "COLUMNS: " + " | ".join(df.columns.astype(str)) + "\n\n"

                    # Add sample data (first few rows)
                    sample_rows = min(20, len(df))
                    for idx in range(sample_rows):
                        row_data = []
                        for col in df.columns:
                            value = df.iloc[idx][col]
                            if pd.isna(value):
                                row_data.append("N/A")
                            elif isinstance(value, (int, float)):
                                if abs(value) > 1000000:
                                    row_data.append(f"{value/1000000:.2f}M")
                                elif abs(value) > 1000:
                                    row_data.append(f"{value/1000:.2f}K")
                                else:
                                    row_data.append(f"{value}")
                            else:
                                row_data.append(str(value)[:50])  # Limit cell length

                        sheet_text += " | ".join(row_data) + "\n"

                    if len(df) > sample_rows:
                        sheet_text += f"... and {len(df) - sample_rows} more rows\n"

                    content["text"] += sheet_text + "\n\n"

                    # Store sheet metadata
                    content["sheets"].append({
                        "name": sheet_name,
                        "rows": len(df),
                        "columns": len(df.columns),
                        "column_names": df.columns.tolist(),
                        "data_types": df.dtypes.astype(str).to_dict(),
                        "sample_data": df.head(5).to_dict("records") if len(df) > 0 else []
                    })

                    # Store as table for RAG processing
                    content["tables"].append({
                        "sheet": sheet_name,
                        "data": df.head(self.max_table_rows).values.tolist(),
                        "columns": df.columns.tolist(),
                        "shape": df.shape,
                        "summary": self._generate_table_summary(df)
                    })

                except Exception as sheet_error:
                    logger.warning(f"Error processing sheet '{sheet_name}': {sheet_error}")
                    continue

            content["metadata"] = {
                "total_sheets": len(excel_file.sheet_names),
                "processed_sheets": len(content["sheets"]),
                "total_tables": len(content["tables"])
            }

            logger.info(f"Excel processed: {len(content['sheets'])} sheets, {len(content['tables'])} tables")

        except Exception as e:
            logger.error(f"Error processing Excel file: {e}")
            content["text"] = f"Error processing Excel file: {str(e)}"
            content["metadata"]["error"] = str(e)

        return content

    def _process_csv(self, file_path: str) -> Dict[str, Any]:
        """Extract data from CSV files (CPU-optimized)"""
        content = {
            "text": "",
            "tables": [],
            "metadata": {}
        }

        try:
            # Read CSV with automatic encoding detection and row limit
            encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
            df = None

            for encoding in encodings:
                try:
                    df = pd.read_csv(
                        file_path, 
                        encoding=encoding,
                        nrows=self.max_excel_rows
                    )
                    break
                except UnicodeDecodeError:
                    continue

            if df is None:
                raise ValueError("Could not read CSV file with any supported encoding")

            # Clean and process
            df.columns = [self._clean_column_name(col) for col in df.columns]
            df = df.dropna(how='all').dropna(axis=1, how='all')

            if df.empty:
                content["text"] = "CSV file is empty after cleaning"
                return content

            # Generate text representation
            content["text"] = f"CSV DATA SUMMARY\n"
            content["text"] += "=" * 50 + "\n"
            content["text"] += f"Rows: {len(df)}, Columns: {len(df.columns)}\n\n"
            content["text"] += f"COLUMNS: {' | '.join(df.columns)}\n\n"

            # Add sample data
            sample_size = min(25, len(df))
            content["text"] += f"SAMPLE DATA ({sample_size} rows):\n"
            content["text"] += df.head(sample_size).to_string(index=False, max_cols=10) + "\n"

            if len(df) > sample_size:
                content["text"] += f"\n... and {len(df) - sample_size} more rows"

            # Store table data
            content["tables"].append({
                "data": df.head(self.max_table_rows).values.tolist(),
                "columns": df.columns.tolist(),
                "shape": df.shape,
                "summary": self._generate_table_summary(df)
            })

            content["metadata"] = {
                "rows": len(df),
                "columns": len(df.columns),
                "column_names": df.columns.tolist(),
                "data_types": df.dtypes.astype(str).to_dict()
            }

            logger.info(f"CSV processed: {len(df)} rows, {len(df.columns)} columns")

        except Exception as e:
            logger.error(f"Error processing CSV file: {e}")
            content["text"] = f"Error processing CSV file: {str(e)}"
            content["metadata"]["error"] = str(e)

        return content

    def _process_docx(self, file_path: str) -> Dict[str, Any]:
        """Extract text from Word documents"""
        content = {
            "text": "",
            "tables": [],
            "metadata": {}
        }

        try:
            from docx import Document
            doc = Document(file_path)

            # Extract paragraphs
            paragraphs = []
            for para in doc.paragraphs:
                text = para.text.strip()
                if text:
                    paragraphs.append(text)

            content["text"] = "\n".join(paragraphs)

            # Extract tables
            for table_idx, table in enumerate(doc.tables[:5]):  # Limit tables
                try:
                    table_data = []
                    for row in table.rows:
                        row_data = [cell.text.strip() for cell in row.cells]
                        table_data.append(row_data)

                    if table_data:
                        processed_table = self._process_table_data(table_data)
                        if processed_table:
                            content["tables"].append({
                                "table_index": table_idx,
                                **processed_table
                            })
                except Exception as e:
                    logger.warning(f"Error processing table {table_idx}: {e}")

            content["metadata"] = {
                "paragraphs": len(paragraphs),
                "tables": len(content["tables"]),
                "word_count": len(content["text"].split())
            }

        except ImportError:
            content["text"] = "python-docx package required for Word document processing"
        except Exception as e:
            logger.error(f"Error processing Word document: {e}")
            content["text"] = f"Error processing Word document: {str(e)}"

        return content

    def _process_text(self, file_path: str) -> Dict[str, Any]:
        """Extract text from plain text files"""
        content = {
            "text": "",
            "tables": [],
            "metadata": {}
        }

        try:
            encodings = ['utf-8', 'latin-1', 'cp1252']

            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding) as f:
                        text = f.read()
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise ValueError("Could not decode text file")

            content["text"] = self._clean_text(text)
            content["metadata"] = {
                "characters": len(text),
                "words": len(text.split()),
                "lines": len(text.splitlines())
            }

        except Exception as e:
            logger.error(f"Error processing text file: {e}")
            content["text"] = f"Error processing text file: {str(e)}"

        return content

    def _clean_text(self, text: str) -> str:
        """Clean and normalize text content"""
        if not text:
            return ""

        # Remove excessive whitespace
        text = ' '.join(text.split())

        # Remove non-printable characters except newlines and tabs
        text = ''.join(char for char in text if char.isprintable() or char in '\n\t')

        # Normalize line endings
        text = text.replace('\r\n', '\n').replace('\r', '\n')

        # Remove excessive newlines
        while '\n\n\n' in text:
            text = text.replace('\n\n\n', '\n\n')

        return text.strip()

    def _clean_column_name(self, col_name: str) -> str:
        """Clean column names for better processing"""
        if pd.isna(col_name):
            return "unnamed_column"

        name = str(col_name).strip()

        # Replace problematic characters
        name = name.replace(' ', '_').replace('-', '_').replace('.', '_')

        # Remove non-alphanumeric characters except underscores
        name = ''.join(char for char in name if char.isalnum() or char == '_')

        # Ensure it starts with a letter
        if name and not name[0].isalpha():
            name = 'col_' + name

        return name or "unnamed_column"

    def _process_table_data(self, table_data: List[List[str]]) -> Optional[Dict[str, Any]]:
        """Process raw table data into structured format"""
        if not table_data or len(table_data) < 2:
            return None

        try:
            # First row as headers
            headers = [self._clean_column_name(cell) for cell in table_data[0]]

            # Data rows
            data_rows = table_data[1:self.max_table_rows + 1]  # Limit rows

            # Clean data rows
            cleaned_rows = []
            for row in data_rows:
                # Pad row to match header length
                while len(row) < len(headers):
                    row.append("")

                # Trim row to match header length
                row = row[:len(headers)]

                cleaned_rows.append(row)

            if not cleaned_rows:
                return None

            return {
                "data": cleaned_rows,
                "columns": headers,
                "shape": (len(cleaned_rows), len(headers))
            }

        except Exception as e:
            logger.warning(f"Error processing table data: {e}")
            return None

    def _generate_table_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate summary statistics for a table"""
        try:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

            summary = {
                "numeric_columns": len(numeric_cols),
                "text_columns": len(df.columns) - len(numeric_cols),
                "total_rows": len(df),
                "null_cells": df.isnull().sum().sum()
            }

            if numeric_cols:
                summary["numeric_summary"] = {}
                for col in numeric_cols[:5]:  # Limit to first 5 numeric columns
                    try:
                        series = df[col].dropna()
                        if len(series) > 0:
                            summary["numeric_summary"][col] = {
                                "min": float(series.min()),
                                "max": float(series.max()),
                                "mean": float(series.mean()),
                                "count": int(len(series))
                            }
                    except Exception:
                        continue

            return summary

        except Exception as e:
            logger.warning(f"Error generating table summary: {e}")
            return {"error": str(e)}

    async def _store_document(self, metadata: Dict[str, Any]):
        """Store document metadata and content"""
        storage_dir = "document_storage"
        os.makedirs(storage_dir, exist_ok=True)

        file_path = os.path.join(storage_dir, f"{metadata['doc_id']}.json")

        try:
            async with aiofiles.open(file_path, "w") as f:
                await f.write(json.dumps(metadata, indent=2, default=str))
        except Exception as e:
            logger.error(f"Error storing document metadata: {e}")
            raise

    async def get_document_content(self, doc_id: str) -> Dict[str, Any]:
        """Retrieve stored document content"""
        file_path = os.path.join("document_storage", f"{doc_id}.json")

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Document {doc_id} not found")

        try:
            async with aiofiles.open(file_path, "r") as f:
                content = await f.read()
                return json.loads(content)
        except Exception as e:
            logger.error(f"Error retrieving document {doc_id}: {e}")
            raise

    def get_processing_stats(self) -> Dict[str, Any]:
        """Get processing statistics"""
        memory = psutil.virtual_memory()

        return {
            "max_workers": self.max_workers,
            "max_file_size_mb": self.max_file_size_mb,
            "max_pdf_pages": self.max_pdf_pages,
            "supported_formats": list(self.supported_types.keys()),
            "memory_usage_percent": memory.percent,
            "cpu_count": os.cpu_count()
        }

    def __del__(self):
        """Cleanup thread pool on destruction"""
        if hasattr(self, 'thread_pool'):
            self.thread_pool.shutdown(wait=False)
