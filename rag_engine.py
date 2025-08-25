import openai
import numpy as np
import logging
import os
import asyncio
import json
from datetime import datetime
from typing import List, Dict, Any, Optional
import tiktoken


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGEngine:
    def __init__(self):
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        if not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required")

        # Initialize OpenAI client
        self.client = openai.OpenAI(api_key=self.openai_api_key)

        # CPU-optimized configurations
        self.chunk_size = 1200  # Smaller chunks for CPU processing
        self.chunk_overlap = 200
        self.max_retrieval_docs = 8  # Reduced for CPU efficiency

        # Store vector stores per user session
        self.vector_stores = {}

        # Initialize the tokenizer for text splitting
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

        # Enhanced financial analysis prompt template
        self.financial_prompt = """
You are an expert financial analyst AI assistant specializing in precise credit analysis and financial document review. 
Your responses must be extremely accurate and data-driven.

FINANCIAL CONTEXT:
{context}

CONVERSATION HISTORY:
{chat_history}

CURRENT QUESTION: {question}

CRITICAL ACCURACY REQUIREMENTS:
1. Extract EXACT numerical values from the documents - never approximate or estimate
2. Preserve ALL units of measurement exactly as stated (millions, thousands, %, ratios)
3. Maintain PRECISE labels and time periods as they appear in the documents
4. If creating visualizations, provide STRUCTURED data with exact labels and values
5. Always cite specific document sections for any numerical claims
6. Never mix different time periods or categories in the same analysis
7. Clearly distinguish between different types of financial metrics

DATA EXTRACTION FOR VISUALIZATION:
When the user requests charts, graphs, or visual analysis, you MUST:
1. Extract the EXACT numerical values from the documents
2. Preserve the EXACT labels/categories as they appear
3. Maintain the EXACT units (specify if values are in thousands, millions, percentages, ratios)
4. Include the EXACT time periods or categories
5. Provide data in this EXACT format:

EXTRACTED_DATA_START
Labels: [exact label 1, exact label 2, exact label 3, ...]
Values: [exact value 1, exact value 2, exact value 3, ...]
Unit: [exact unit like "$", "%", "ratio", "thousands", "millions"]
Data_Type: [currency/percentage/ratio/count]
Time_Period: [if applicable, exact time periods]
Source: [document name and page/section]
EXTRACTED_DATA_END

RESPONSE REQUIREMENTS:
- Start with key findings using EXACT numbers from documents
- Provide detailed analysis with PRECISE calculations
- Include specific document references (page numbers, sections)
- For visualization requests, use the EXTRACTED_DATA format above
- Never round numbers unless specifically requested
- Always specify units and time periods

FINANCIAL ANALYSIS:
"""

    def _split_text(self, text: str) -> List[str]:
        """Split text into chunks using tiktoken"""
        tokens = self.tokenizer.encode(text)
        chunks = []
        current_chunk = []
        current_size = 0

        for token in tokens:
            current_chunk.append(token)
            current_size += 1

            if current_size >= self.chunk_size:
                chunk_text = self.tokenizer.decode(current_chunk)
                chunks.append(chunk_text)
                current_chunk = current_chunk[-self.chunk_overlap:]
                current_size = len(current_chunk)

        if current_chunk:
            chunk_text = self.tokenizer.decode(current_chunk)
            chunks.append(chunk_text)

        return chunks

    async def initialize(self):
        """Initialize the RAG engine with CPU optimizations"""
        logger.info("Initializing RAG Engine for CPU-only processing...")

        # Pre-warm the embeddings model with a small test
        try:
            await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.client.embeddings.create(
                    model="text-embedding-3-large",
                    input=["test financial document"]
                )
            )
            logger.info("✅ RAG Engine initialized successfully")
        except Exception as e:
            logger.error(f"❌ Failed to initialize embeddings: {e}")
            raise

    async def add_documents(self, user_id: str, session_id: str, documents: List[Dict[str, Any]]):
        """Add documents to user-specific vector store with maximum accuracy"""
        session_key = f"{user_id}:{session_id}"

        logger.info(f"Processing {len(documents)} documents for session {session_key} with high accuracy")

        texts = []
        metadatas = []

        # Process documents into chunks
        for doc_idx, doc in enumerate(documents):
            try:
                content = doc.get("content", {})

                # Process main text content
                if content.get("text"):
                    chunks = self._split_text(content["text"])

                    for i, chunk in enumerate(chunks):
                        if len(chunk.strip()) > 20:
                            enhanced_chunk = self._enhance_chunk_context(chunk, doc, i)
                            texts.append(enhanced_chunk)
                            metadatas.append({
                                "doc_id": doc["doc_id"],
                                "filename": doc["filename"],
                                "chunk_id": i,
                                "chunk_start": i * self.chunk_size,
                                "doc_index": doc_idx,
                                "type": "text",
                                "user_id": user_id,
                                "session_id": session_id,
                                "total_chunks": len(chunks)
                            })

                # Process tables
                if content.get("tables"):
                    for j, table in enumerate(content["tables"]):
                        if isinstance(table.get("data"), list):
                            table_text = self._table_to_accurate_text(table, doc, j)
                            if len(table_text.strip()) > 50:
                                texts.append(table_text)
                                metadatas.append({
                                    "doc_id": doc["doc_id"],
                                    "filename": doc["filename"],
                                    "table_id": j,
                                    "doc_index": doc_idx,
                                    "type": "table",
                                    "user_id": user_id,
                                    "session_id": session_id,
                                    "table_rows": len(table.get("data", [])),
                                    "table_cols": len(table.get("columns", []))
                                })

            except Exception as e:
                logger.warning(f"Error processing document {doc.get('filename', 'unknown')}: {e}")
                continue

        if texts:
            logger.info(f"Creating embeddings for {len(texts)} text chunks...")

            try:
                # Create embeddings using OpenAI API directly
                batch_size = 50
                all_embeddings = []

                for i in range(0, len(texts), batch_size):
                    batch_texts = texts[i:i + batch_size]

                    response = await asyncio.get_event_loop().run_in_executor(
                        None,
                        lambda: self.client.embeddings.create(
                            model="text-embedding-3-large",
                            input=batch_texts
                        )
                    )

                    batch_embeddings = [item.embedding for item in response.data]
                    all_embeddings.extend(batch_embeddings)

                    logger.info(f"Processed embedding batch {i // batch_size + 1}/{(len(texts) - 1) // batch_size + 1}")

                # Initialize or update vector store
                if session_key not in self.vector_stores:
                    self.vector_stores[session_key] = SimpleVectorStore()

                self.vector_stores[session_key].add_texts(texts, metadatas, all_embeddings)
                logger.info(f"✅ Successfully processed {len(texts)} chunks for session {session_key}")

            except Exception as e:
                logger.error(f"❌ Error creating embeddings: {e}")
                raise

    def _enhance_chunk_context(self, chunk: str, doc: Dict[str, Any], chunk_id: int) -> str:
        """Enhance chunk with context for better accuracy"""

        context_header = f"Document: {doc.get('filename', 'Unknown')}\n"
        context_header += f"Chunk {chunk_id + 1}\n"
        context_header += "=" * 50 + "\n"

        return context_header + chunk

    def _table_to_accurate_text(self, table: Dict[str, Any], doc: Dict[str, Any], table_id: int) -> str:
        """Convert table data to highly accurate text representation"""
        if not table.get("data") or not table.get("columns"):
            return ""

        try:
            text = f"FINANCIAL DATA TABLE from {doc.get('filename', 'Unknown')} (Table {table_id + 1})\n"
            text += "=" * 80 + "\n"

            # Add column headers with precise alignment
            columns = table["columns"]
            text += " | ".join(f"{str(col):>15}" for col in columns) + "\n"
            text += "-" * (16 * len(columns) + (len(columns) - 1) * 3) + "\n"

            # Add ALL data rows for maximum accuracy
            for row_idx, row in enumerate(table["data"]):
                if isinstance(row, list):
                    row_data = row[:len(columns)]  # Match column count
                    formatted_row = []

                    for cell in row_data:
                        # Preserve exact formatting for financial numbers
                        if isinstance(cell, (int, float)):
                            if abs(cell) >= 1000000000:
                                formatted_row.append(f"{cell:>15,.0f}")
                            elif abs(cell) >= 1000000:
                                formatted_row.append(f"{cell:>15,.0f}")
                            elif abs(cell) >= 1000:
                                formatted_row.append(f"{cell:>15,.2f}")
                            else:
                                formatted_row.append(f"{cell:>15.2f}")
                        else:
                            formatted_row.append(f"{str(cell)[:15]:>15}")

                    text += " | ".join(formatted_row) + "\n"

            text += "\nTable Summary:\n"
            text += f"- Rows: {len(table['data'])}\n"
            text += f"- Columns: {len(columns)}\n"
            text += f"- Column Names: {', '.join(columns)}\n"

            return text

        except Exception as e:
            logger.warning(f"Error processing table: {e}")
            return f"Error processing table from {doc.get('filename', 'Unknown')}: {str(e)}"


    def _table_to_text(self, table: Dict[str, Any]) -> str:
        """Convert table data to text representation (optimized for CPU)"""
        if not table.get("data") or not table.get("columns"):
            return ""

        try:
            text = f"Financial Data Table:\n"

            # Add column headers
            columns = table["columns"][:10]  # Limit columns for readability
            text += " | ".join(str(col) for col in columns) + "\n"
            text += "-" * (len(" | ".join(columns)) + 10) + "\n"

            # Add data rows (limit for CPU efficiency)
            max_rows = 20
            data_rows = table["data"][:max_rows]

            for row in data_rows:
                if isinstance(row, list):
                    row_data = row[:len(columns)]  # Match column count
                    formatted_row = []

                    for cell in row_data:
                        # Format financial numbers properly
                        if isinstance(cell, (int, float)):
                            if abs(cell) > 1000000:
                                formatted_row.append(f"{cell/1000000:.2f}M")
                            elif abs(cell) > 1000:
                                formatted_row.append(f"{cell/1000:.2f}K")
                            else:
                                formatted_row.append(f"{cell}")
                        else:
                            formatted_row.append(str(cell)[:50])  # Limit cell length

                    text += " | ".join(formatted_row) + "\n"

            if len(table["data"]) > max_rows:
                text += f"... and {len(table['data']) - max_rows} more rows\n"

            #return text[:2000]  # Limit total table text length
            return text

        except Exception as e:
            logger.warning(f"Error processing table: {e}")
            return f"Error processing table: {str(e)}"

    async def generate_response(
        self,
        query: str,
        user_id: str,
        session_id: str,
        chat_history: List[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        """Generate response using RAG with OpenAI"""
        session_key = f"{user_id}:{session_id}"

        if session_key not in self.vector_stores:
            return {
                "content": "I don't have access to any documents for this session. Please upload financial documents first to begin analysis.",
                "sources": [],
                "extracted_data": None
            }

        try:
            logger.info(f"Generating response for query: {query[:100]}...")

            # Get query embedding
            query_response = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.client.embeddings.create(
                    model="text-embedding-3-large",
                    input=[query]
                )
            )
            query_embedding = query_response.data[0].embedding

            # Get relevant documents
            relevant_docs = self.vector_stores[session_key].similarity_search(
                query_embedding,
                k=self.max_retrieval_docs
            )

            # Prepare context
            context_chunks = []
            total_length = 0
            max_context_length = 6000

            for doc in relevant_docs:
                chunk_text = doc["content"]
                if total_length + len(chunk_text) <= max_context_length:
                    context_chunks.append(chunk_text)
                    total_length += len(chunk_text)
                else:
                    remaining_space = max_context_length - total_length
                    if remaining_space > 500:
                        context_chunks.append(chunk_text[:remaining_space])
                    break

            context = "\n\n".join(context_chunks)

            # Prepare chat history
            history_text = ""
            if chat_history:
                recent_history = chat_history[-10:]  # Keep last 10 messages
                for msg in recent_history:
                    role = "Human" if msg.role == "user" else "Assistant"
                    content = msg.content[:500]
                    history_text += f"{role}: {content}\n"

            # Generate response using OpenAI
            prompt = self.financial_prompt.format(
                context=context,
                question=query,
                chat_history=history_text
            )

            messages = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": query}
            ]

            response = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.client.chat.completions.create(
                    model="gpt-4",
                    messages=messages,
                    temperature=0.1,
                    max_tokens=1200
                )
            )

            # Get the response content (updated for new OpenAI API)
            response_content = response.choices[0].message.content

            # Extract sources
            sources = []
            seen_docs = set()

            for doc in relevant_docs:
                doc_key = (doc["metadata"]["filename"], doc["metadata"]["doc_id"])
                if doc_key not in seen_docs:
                    sources.append({
                        "filename": doc["metadata"]["filename"],
                        "doc_id": doc["metadata"]["doc_id"],
                        "type": doc["metadata"]["type"],
                        "relevance_score": doc["similarity"]
                    })
                    seen_docs.add(doc_key)

            # Extract data for visualization
            extracted_data = await self._extract_financial_data_accurately(context, query, response_content)
            suggested_chart = await self._suggest_accurate_chart_type(query, response_content, extracted_data)

            logger.info("✅ Response generated successfully")

            return {
                "content": response_content,
                "sources": sources[:5],
                "extracted_data": extracted_data,
                "suggested_chart_type": suggested_chart,
                "processing_time": "optimized_for_cpu"
            }

        except Exception as e:
            logger.error(f"❌ Error generating response: {e}")
            return {
                "content": f"I encountered an error while analyzing your financial documents: {str(e)}. Please try rephrasing your question or contact support if the issue persists.",
                "sources": [],
                "extracted_data": None
            }

    async def _extract_financial_data_accurately(self, context: str, query: str, response: str) -> Optional[
        Dict[str, Any]]:
        """Extract financial data with maximum accuracy"""
        try:
            # Check if visualization is requested
            visualization_keywords = [
                "chart", "graph", "plot", "visualize", "show", "display",
                "trend", "compare", "breakdown", "analysis", "over time", "create"
            ]

            if not any(keyword in query.lower() for keyword in visualization_keywords):
                return None

            # Look for structured data in the response first
            extracted_data_match = re.search(
                r'EXTRACTED_DATA_START\s*(.+?)\s*EXTRACTED_DATA_END',
                response,
                re.DOTALL | re.IGNORECASE
            )

            if extracted_data_match:
                return self._parse_structured_data(extracted_data_match.group(1))

            # Fallback to comprehensive pattern matching
            return await self._extract_data_from_patterns(context, query, response)

        except Exception as e:
            logger.warning(f"Error extracting financial data accurately: {e}")
            return None

    def _parse_structured_data(self, structured_text: str) -> Optional[Dict[str, Any]]:
        """Parse structured data from LLM response"""
        try:
            data = {}

            # Extract labels
            labels_match = re.search(r'Labels:\s*\[(.+?)\]', structured_text, re.IGNORECASE)
            if labels_match:
                labels_str = labels_match.group(1)
                data['labels'] = [label.strip().strip('"').strip("'") for label in labels_str.split(',')]

            # Extract values
            values_match = re.search(r'Values:\s*\[(.+?)\]', structured_text, re.IGNORECASE)
            if values_match:
                values_str = values_match.group(1)
                values = []
                for val_str in values_str.split(','):
                    try:
                        # Clean and convert value
                        val_clean = val_str.strip().replace(',', '')
                        values.append(float(val_clean))
                    except ValueError:
                        continue
                data['values'] = values

            # Extract unit
            unit_match = re.search(r'Unit:\s*(.+?)(?:\n|$)', structured_text, re.IGNORECASE)
            if unit_match:
                data['unit'] = unit_match.group(1).strip().strip('"').strip("'")

            # Extract data type
            type_match = re.search(r'Data_Type:\s*(.+?)(?:\n|$)', structured_text, re.IGNORECASE)
            if type_match:
                data['value_type'] = type_match.group(1).strip().strip('"').strip("'")

            # Extract time period
            period_match = re.search(r'Time_Period:\s*(.+?)(?:\n|$)', structured_text, re.IGNORECASE)
            if period_match:
                data['time_period'] = period_match.group(1).strip().strip('"').strip("'")

            # Extract source
            source_match = re.search(r'Source:\s*(.+?)(?:\n|$)', structured_text, re.IGNORECASE)
            if source_match:
                data['source'] = source_match.group(1).strip().strip('"').strip("'")

            # Validate we have the minimum required data
            if 'labels' in data and 'values' in data and len(data['labels']) == len(data['values']) and len(data['values']) >= 2:
                data['extraction_method'] = 'structured_llm_response'
                return data

        except Exception as e:
            logger.warning(f"Error parsing structured data: {e}")

        return None

    async def _extract_data_from_patterns(self, context: str, query: str, response: str) -> Optional[Dict[str, Any]]:
        """Extract data using comprehensive pattern matching"""
        try:
            all_text = f"{context} {response}"
            query_lower = query.lower()

            # Determine data type from query
            if any(word in query_lower for word in ['revenue', 'profit', 'sales', 'income', 'cost', 'expense']):
                data_type = 'currency'
                patterns = self.financial_patterns['currency']
                unit = '$'
            elif any(word in query_lower for word in ['percentage', '%', 'margin', 'growth', 'rate']):
                data_type = 'percentage'
                patterns = self.financial_patterns['percentage']
                unit = '%'
            elif any(word in query_lower for word in ['ratio', 'times', 'multiple']):
                data_type = 'ratio'
                patterns = self.financial_patterns['ratio']
                unit = 'x'
            else:
                # Generic extraction
                patterns = [r'([0-9,]+(?:\.[0-9]+)?)']
                data_type = 'numeric'
                unit = ''

            # Extract values and try to find corresponding labels
            extracted_data = []

            for pattern in patterns:
                matches = re.finditer(pattern, all_text, re.IGNORECASE)
                for match in matches:
                    try:
                        # Extract value and context
                        if match.groups():
                            value_str = match.group(1) if match.groups() else match.group(0)
                            multiplier_str = match.group(2) if len(match.groups()) > 1 else ''
                        else:
                            value_str = match.group(0)
                            multiplier_str = ''

                        # Parse numeric value
                        value = float(value_str.replace(',', ''))

                        # Apply multiplier
                        if multiplier_str:
                            multiplier_str = multiplier_str.upper()
                            if multiplier_str in ['M', 'MILLION']:
                                value *= 1000000
                            elif multiplier_str in ['B', 'BILLION']:
                                value *= 1000000000
                            elif multiplier_str in ['K', 'THOUSAND']:
                                value *= 1000

                        # Try to find label near this value
                        start_pos = max(0, match.start() - 100)
                        end_pos = min(len(all_text), match.end() + 100)
                        context_around = all_text[start_pos:end_pos]

                        label = self._extract_label_from_context(context_around, match.start() - start_pos)

                        extracted_data.append({
                            'value': value,
                            'label': label,
                            'context': context_around.strip()
                        })

                    except (ValueError, IndexError):
                        continue

            # Group and clean extracted data
            if len(extracted_data) >= 2:
                # Remove duplicates and sort
                unique_data = []
                seen_values = set()

                for item in extracted_data:
                    value_key = (round(item['value'], 2), item['label'])
                    if value_key not in seen_values:
                        unique_data.append(item)
                        seen_values.add(value_key)

                if len(unique_data) >= 2:
                    return {
                        "labels": [item['label'] for item in unique_data[:10]],  # Limit to 10 points
                        "values": [item['value'] for item in unique_data[:10]],
                        "data_type": data_type,
                        "unit": unit,
                        "value_type": data_type,
                        "extraction_method": "comprehensive_pattern_matching",
                        "context": "financial_analysis"
                    }

        except Exception as e:
            logger.warning(f"Error in pattern-based extraction: {e}")

        return None

    def _extract_label_from_context(self, context: str, value_position: int) -> str:
        """Extract meaningful label from context around a value"""

        # Look for common financial terms before the value
        financial_terms = [
            'revenue', 'sales', 'income', 'profit', 'earnings', 'ebitda',
            'expenses', 'costs', 'margin', 'ratio', 'growth', 'rate',
            'assets', 'liabilities', 'equity', 'debt', 'cash',
            'q1', 'q2', 'q3', 'q4', 'quarter', 'quarterly',
            'jan', 'feb', 'mar', 'apr', 'may', 'jun',
            'jul', 'aug', 'sep', 'oct', 'nov', 'dec'
        ]

        # Get text before the value
        before_value = context[:value_position].lower().split()[-5:]  # Last 5 words
        after_value = context[value_position:].lower().split()[:3]  # Next 3 words

        # Look for financial terms
        for term in financial_terms:
            if term in ' '.join(before_value + after_value):
                return term.title()

        # Look for capitalized words (likely proper labels)
        words_around = context[max(0, value_position - 50):value_position + 50].split()
        for word in words_around:
            if word[0].isupper() and len(word) > 2 and not word.isupper():
                return word

        # Default label
        return "Financial Metric"

    async def _suggest_accurate_chart_type(self, query: str, response: str, extracted_data: Optional[Dict[str, Any]]) -> \
    Optional[str]:
        """Suggest chart type with high accuracy based on data analysis"""

        query_lower = query.lower()
        response_lower = response.lower()

        # Explicit chart type requests (highest priority)
        chart_type_mapping = {
            'line': ['line', 'trend', 'over time', 'timeline', 'progression'],
            'bar': ['bar', 'compare', 'comparison', 'versus', 'vs', 'against'],
            'pie': ['pie', 'breakdown', 'proportion', 'share', 'distribution', 'composition'],
            'scatter': ['scatter', 'correlation', 'relationship'],
            'table': ['table', 'tabular', 'list']
        }

        for chart_type, keywords in chart_type_mapping.items():
            if any(keyword in query_lower for keyword in keywords):
                return chart_type

        # Data-driven decisions
        if extracted_data:
            values = extracted_data.get('values', [])
            labels = extracted_data.get('labels', [])
            value_type = extracted_data.get('value_type', 'numeric')

            # Time series detection
            if self._is_time_series_data(labels):
                return 'line'

            # Percentage data that sums to ~100
            if value_type == 'percentage' and len(values) <= 8:
                total = sum(values)
                if 95 <= total <= 105:
                    return 'pie'

            # Categorical comparisons
            if len(values) <= 12 and not self._is_time_series_data(labels):
                return 'bar'

            # Large datasets
            if len(values) > 12:
                return 'line'

        # Default based on query analysis
        if any(word in response_lower for word in ['trend', 'over time', 'period', 'quarterly', 'monthly']):
            return 'line'
        elif any(word in response_lower for word in ['compare', 'versus', 'against']):
            return 'bar'
        elif any(word in response_lower for word in ['%', 'percent', 'proportion']):
            return 'pie'

        return 'bar'  # Safe default

    def _is_time_series_data(self, labels: List[str]) -> bool:
        """Accurately detect time series data"""

        if not labels:
            return False

        labels_str = ' '.join(str(label).lower() for label in labels)

        time_indicators = [
            r'q[1-4]', r'quarter', r'quarterly',
            r'20\d{2}', r'fy', r'fiscal',
            r'jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec',
            r'month', r'year', r'annual'
        ]

        return any(re.search(pattern, labels_str) for pattern in time_indicators)

    async def _extract_numerical_data_enhanced(self, context: str, query: str, response: str) -> Optional[
        Dict[str, Any]]:
        """Enhanced numerical data extraction with proper labels and units"""
        try:
            # Check if visualization is requested
            visualization_keywords = [
                "chart", "graph", "plot", "visualize", "show", "trend",
                "compare", "breakdown", "analysis", "over time"
            ]

            if not any(keyword in query.lower() for keyword in visualization_keywords):
                return None

            # Enhanced pattern matching for financial data with units (FIXED regex)
            financial_patterns = {
                'currency': {
                    'patterns': [
                        r'\$([0-9,]+(?:\.[0-9]+)?)\s*(million|M|billion|B|thousand|K)?',
                        r'([0-9,]+(?:\.[0-9]+)?)\s*(million|M|billion|B|thousand|K)?\s*dollars?',
                        r'revenue[^0-9]*\$?([0-9,]+(?:\.[0-9]+)?)\s*(million|M|billion|B|thousand|K)?',
                        r'profit[^0-9]*\$?([0-9,]+(?:\.[0-9]+)?)\s*(million|M|billion|B|thousand|K)?',
                        r'sales[^0-9]*\$?([0-9,]+(?:\.[0-9]+)?)\s*(million|M|billion|B|thousand|K)?'
                    ],
                    'unit': '$',
                    'labels': ['Revenue', 'Profit', 'Sales', 'Expenses', 'Income']
                },
                'percentage': {
                    'patterns': [
                        r'([0-9]+(?:\.[0-9]+)?)\s*%',
                        r'([0-9]+(?:\.[0-9]+)?)\s*percent',
                        r'margin[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*%',
                        r'growth[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*%'
                    ],
                    'unit': '%',
                    'labels': ['Margin', 'Growth', 'Return', 'Rate', 'Percentage']
                },
                'ratio': {
                    'patterns': [
                        r'ratio[^0-9]*([0-9]+(?:\.[0-9]+)?)',
                        r'([0-9]+(?:\.[0-9]+)?)[^0-9]*times',
                        r'current\s+ratio[^0-9]*([0-9]+(?:\.[0-9]+)?)',
                        r'debt[^0-9]*equity[^0-9]*([0-9]+(?:\.[0-9]+)?)'
                    ],
                    'unit': 'x',
                    'labels': ['Current Ratio', 'Debt-to-Equity', 'Quick Ratio', 'P/E Ratio']
                }
            }

            # Extract data based on query context and response content
            all_text = f"{context} {response}"
            extracted_values = []
            extracted_labels = []
            data_type = 'numeric'
            unit = ''

            # Determine data type from query
            query_lower = query.lower()
            if any(word in query_lower for word in ['revenue', 'profit', 'sales', 'income', 'cost', 'expense']):
                data_type = 'currency'
                patterns = financial_patterns['currency']['patterns']
                unit = '$'
                base_labels = financial_patterns['currency']['labels']
            elif any(word in query_lower for word in ['percentage', '%', 'margin', 'growth', 'rate']):
                data_type = 'percentage'
                patterns = financial_patterns['percentage']['patterns']
                unit = '%'
                base_labels = financial_patterns['percentage']['labels']
            elif any(word in query_lower for word in ['ratio', 'times', 'multiple']):
                data_type = 'ratio'
                patterns = financial_patterns['ratio']['patterns']
                unit = 'x'
                base_labels = financial_patterns['ratio']['labels']
            else:
                # Generic number extraction
                patterns = [r'([0-9,]+(?:\.[0-9]+)?)']
                base_labels = ['Value']

            # Extract values using patterns
            for pattern in patterns:
                matches = re.findall(pattern, all_text, re.IGNORECASE)
                for match in matches[:10]:  # Limit to 10 matches
                    if isinstance(match, tuple):
                        value_str = match[0]
                        multiplier_str = match[1] if len(match) > 1 else ''
                    else:
                        value_str = match
                        multiplier_str = ''

                    try:
                        # Parse numeric value
                        value = float(value_str.replace(',', ''))

                        # Apply multiplier
                        if multiplier_str:
                            multiplier_str = multiplier_str.upper()
                            if multiplier_str in ['M', 'MILLION']:
                                value *= 1000000
                            elif multiplier_str in ['B', 'BILLION']:
                                value *= 1000000000
                            elif multiplier_str in ['K', 'THOUSAND']:
                                value *= 1000

                        extracted_values.append(value)

                        # Generate appropriate label
                        if len(extracted_labels) < len(base_labels):
                            extracted_labels.append(base_labels[len(extracted_labels)])
                        else:
                            extracted_labels.append(f"Item {len(extracted_labels) + 1}")

                    except ValueError:
                        continue

            # If no pattern-specific data found, try generic extraction
            if not extracted_values:
                number_pattern = r'([0-9,]+(?:\.[0-9]+)?)'
                numbers = re.findall(number_pattern, all_text)

                for i, num_str in enumerate(numbers[:8]):  # Limit to 8 numbers
                    try:
                        value = float(num_str.replace(',', ''))
                        if value > 0:  # Only positive values
                            extracted_values.append(value)
                            extracted_labels.append(f"Data Point {i + 1}")
                    except ValueError:
                        continue

            # Return structured data if we have at least 2 data points
            if len(extracted_values) >= 2:
                return {
                    "labels": extracted_labels[:len(extracted_values)],
                    "values": extracted_values,
                    "data_type": data_type,
                    "unit": unit,
                    "value_type": data_type,
                    "extraction_method": "enhanced_pattern_matching",
                    "context": "financial_analysis"
                }

        except Exception as e:
            logger.warning(f"Error extracting numerical data: {e}")

        return None

    async def _extract_numerical_data(self, context: str, query: str) -> Optional[Dict[str, Any]]:
        """Extract numerical data for visualization (CPU-optimized)"""
        try:
            # Simple pattern matching for common financial terms
            visualization_keywords = [
                "chart", "graph", "plot", "visualize", "show", "trend", 
                "compare", "breakdown", "analysis", "over time"
            ]

            if not any(keyword in query.lower() for keyword in visualization_keywords):
                return None

            # Use a simpler extraction method for CPU efficiency
            financial_patterns = {
                "revenue": ["revenue", "sales", "income"],
                "expenses": ["expense", "cost", "spending"],
                "profit": ["profit", "earnings", "net income"],
                "ratio": ["ratio", "percentage", "%"]
            }

            # Basic numerical extraction
            import re
            numbers = re.findall(r'\b\d+(?:,\d{3})*(?:\.\d+)?\b', context)

            if len(numbers) >= 2:
                # Create simple data structure
                labels = []
                values = []

                # Extract up to 10 data points
                for i, num_str in enumerate(numbers[:10]):
                    try:
                        value = float(num_str.replace(',', ''))
                        labels.append(f"Item {i+1}")
                        values.append(value)
                    except ValueError:
                        continue

                if len(values) >= 2:
                    return {
                        "labels": labels,
                        "values": values,
                        "data_type": "financial_data",
                        "extraction_method": "pattern_matching"
                    }

        except Exception as e:
            logger.warning(f"Error extracting numerical data: {e}")

        return None

    async def _suggest_chart_type(self, query: str, response: str) -> Optional[str]:
        """Suggest chart type based on query content (CPU-optimized)"""
        query_lower = query.lower()
        response_lower = response.lower()

        # Simple rule-based chart type suggestion
        if any(word in query_lower for word in ["trend", "over time", "timeline", "quarterly", "monthly", "yearly"]):
            return "line"
        elif any(word in query_lower for word in ["compare", "comparison", "vs", "versus", "between"]):
            return "bar"
        elif any(word in query_lower for word in ["percentage", "proportion", "share", "breakdown", "%"]):
            return "pie"
        elif any(word in query_lower for word in ["correlation", "relationship", "scatter"]):
            return "scatter"
        elif "table" in query_lower:
            return "table"

        return "bar"  # Default

    async def delete_user_documents(self, user_id: str, session_id: str):
        """Delete user session documents from vector store"""
        session_key = f"{user_id}:{session_id}"
        if session_key in self.vector_stores:
            del self.vector_stores[session_key]
            logger.info(f"Deleted documents for session {session_key}")

    def get_memory_usage(self) -> Dict[str, Any]:
        """Get current memory usage statistics"""
        import psutil
        process = psutil.Process()

        return {
            "memory_percent": process.memory_percent(),
            "memory_info": process.memory_info()._asdict(),
            "active_sessions": len(self.vector_stores),
            "cpu_percent": process.cpu_percent()
        }

class SimpleVectorStore:
    def __init__(self):
        self.texts = []
        self.embeddings = []
        self.metadatas = []

    def add_texts(self, texts: List[str], metadatas: List[Dict[str, Any]], embeddings: List[List[float]]):
        self.texts.extend(texts)
        self.embeddings.extend(embeddings)
        self.metadatas.extend(metadatas)

    def similarity_search(self, query_embedding: List[float], k: int = 4) -> List[Dict[str, Any]]:
        if not self.embeddings:
            return []

        # Convert embeddings to numpy for efficient computation
        embeddings_array = np.array(self.embeddings)
        query_array = np.array(query_embedding)

        # Calculate cosine similarity
        similarities = np.dot(embeddings_array, query_array) / (
            np.linalg.norm(embeddings_array, axis=1) * np.linalg.norm(query_array)
        )

        # Get top k indices
        top_k_indices = np.argsort(similarities)[-k:][::-1]

        results = []
        for idx in top_k_indices:
            results.append({
                "content": self.texts[idx],
                "metadata": self.metadatas[idx],
                "similarity": float(similarities[idx])
            })

        return results
