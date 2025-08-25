
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List, Union, Tuple
import json
import asyncio
import logging
import re
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px
from io import BytesIO
import base64

# Configure logging
logger = logging.getLogger(__name__)

# Set high-quality matplotlib settings
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10

class ChartGenerator:
    def __init__(self):
        """Initialize accurate chart generator without CPU constraints"""

        # Accurate configuration - no CPU limitations
        self.max_data_points = 200  # Increased for accuracy
        self.min_data_points = 2

        # Professional color palettes
        self.color_palettes = {
            'financial': ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                         '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'],
            'revenue': ['#2E8B57', '#32CD32', '#90EE90', '#98FB98', '#F0FFF0'],
            'expense': ['#DC143C', '#FF6347', '#FFA07A', '#FFB6C1', '#FFF0F5'],
            'performance': ['#4169E1', '#6495ED', '#87CEEB', '#B0E0E6', '#F0F8FF']
        }

        # Precise unit mappings
        self.unit_patterns = {
            'currency': {
                'symbols': ['$', '£', '€', '¥', '₹', 'USD', 'GBP', 'EUR'],
                'keywords': ['dollar', 'revenue', 'sales', 'income', 'profit', 'cost', 'expense', 'price', 'value'],
                'format_func': self._format_currency
            },
            'percentage': {
                'symbols': ['%', 'percent', 'pct'],
                'keywords': ['percentage', 'margin', 'rate', 'growth', 'ratio', 'share'],
                'format_func': self._format_percentage
            },
            'ratio': {
                'symbols': ['x', 'times', ':'],
                'keywords': ['ratio', 'multiple', 'times', 'leverage', 'coverage'],
                'format_func': self._format_ratio
            },
            'count': {
                'symbols': ['#', 'count', 'qty'],
                'keywords': ['count', 'number', 'quantity', 'units', 'employees', 'customers'],
                'format_func': self._format_count
            }
        }

        # Time pattern recognition
        self.time_patterns = [
            (r'Q[1-4]\s*\d{4}', 'quarterly'),
            (r'\d{4}\s*Q[1-4]', 'quarterly'),
            (r'(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s*\d{4}', 'monthly'),
            (r'\d{4}-(0[1-9]|1[0-2])', 'monthly'),
            (r'\d{4}', 'yearly'),
            (r'(FY|fiscal)\s*\d{4}', 'fiscal_year')
        ]

        logger.info("Accurate Chart Generator initialized for precise financial analysis")

    async def should_generate_chart(self, query: str, response: str) -> bool:
        """Determine if chart generation would be beneficial with high accuracy"""

        # Comprehensive chart indicators
        explicit_chart_requests = [
            'chart', 'graph', 'plot', 'visualize', 'visualization', 'show me', 'display',
            'create a', 'generate', 'draw', 'illustrate'
        ]

        financial_analysis_terms = [
            'trend', 'trends', 'trending', 'over time', 'timeline', 'progression',
            'compare', 'comparison', 'versus', 'vs', 'against', 'relative to',
            'breakdown', 'distribution', 'composition', 'allocation', 'split',
            'growth', 'decline', 'increase', 'decrease', 'change', 'movement',
            'analysis', 'performance', 'metrics', 'indicators', 'kpi'
        ]

        numerical_indicators = [
            'quarterly', 'monthly', 'yearly', 'annual', 'period',
            'q1', 'q2', 'q3', 'q4', 'fy', 'fiscal',
            'revenue', 'profit', 'expenses', 'margin', 'ratio'
        ]

        query_lower = query.lower()
        response_lower = response.lower()

        # Check for explicit requests
        explicit_request = any(term in query_lower for term in explicit_chart_requests)

        # Check for analytical patterns
        analysis_request = any(term in query_lower for term in financial_analysis_terms)

        # Check for numerical content in response
        has_numbers = bool(re.search(r'\d+(?:[.,]\d+)*', response))

        # Check for multiple data points
        number_count = len(re.findall(r'\d+(?:[.,]\d+)*', response))

        return explicit_request or (analysis_request and has_numbers and number_count >= 2)

    async def generate_chart(
        self,
        query: str,
        data: Optional[Dict[str, Any]] = None,
        chart_type: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Generate highly accurate chart with precise labeling and formatting"""

        try:
            # Validate and clean input data
            if not data or not self._validate_chart_data(data):
                logger.warning("Invalid or missing chart data")
                return None

            # Clean and process data for accuracy
            processed_data = await self._clean_and_process_data(data, query)

            if not processed_data:
                logger.warning("Data processing failed")
                return None

            # Determine chart type with high accuracy
            if not chart_type:
                chart_type = await self._determine_optimal_chart_type(query, processed_data)

            # Generate chart with maximum accuracy
            chart_config = await self._create_accurate_chart(chart_type, processed_data, query)

            if chart_config:
                logger.info(f"✅ Generated accurate {chart_type} chart with precise labeling")
                return chart_config

        except Exception as e:
            logger.error(f"❌ Error generating accurate chart: {e}")
            return None

        return None

    async def _clean_and_process_data(self, data: Dict[str, Any], query: str) -> Optional[Dict[str, Any]]:
        """Clean and process data with maximum accuracy"""

        try:
            labels = data.get('labels', [])
            values = data.get('values', [])

            if len(labels) != len(values):
                logger.error(f"Labels ({len(labels)}) and values ({len(values)}) length mismatch")
                return None

            # Create DataFrame for accurate processing
            df = pd.DataFrame({
                'labels': labels,
                'values': values
            })

            # Remove invalid entries
            df = df.dropna()
            df = df[df['values'].apply(lambda x: isinstance(x, (int, float)) and not np.isnan(x) and np.isfinite(x))]

            if len(df) < self.min_data_points:
                logger.error(f"Insufficient valid data points: {len(df)}")
                return None

            # Sort data if it appears to be time-based
            if self._detect_time_series(df['labels'].tolist()):
                df = self._sort_time_series(df)

            # Detect data type and units with high accuracy
            data_context = await self._analyze_data_context(df, query)

            # Format labels and values accurately
            processed_data = {
                'labels': df['labels'].tolist(),
                'values': df['values'].tolist(),
                'data_type': data_context['data_type'],
                'unit': data_context['unit'],
                'value_type': data_context['value_type'],
                'x_axis_title': data_context['x_axis_title'],
                'y_axis_title': data_context['y_axis_title'],
                'chart_title': data_context['chart_title'],
                'time_series': data_context['is_time_series'],
                'original_query': query
            }

            return processed_data

        except Exception as e:
            logger.error(f"Error processing data: {e}")
            return None

    async def _analyze_data_context(self, df: pd.DataFrame, query: str) -> Dict[str, Any]:
        """Analyze data context with maximum accuracy"""

        query_lower = query.lower()
        labels = df['labels'].tolist()
        values = df['values'].tolist()

        # Detect time series
        is_time_series = self._detect_time_series(labels)

        # Analyze query for financial context
        data_type = 'numeric'
        unit = ''
        value_type = 'numeric'

        # Currency detection
        if any(keyword in query_lower for keyword in self.unit_patterns['currency']['keywords']):
            data_type = 'currency'
            unit = '$'
            value_type = 'currency'
        # Percentage detection
        elif any(keyword in query_lower for keyword in self.unit_patterns['percentage']['keywords']) or '%' in query:
            data_type = 'percentage'
            unit = '%'
            value_type = 'percentage'
        # Ratio detection
        elif any(keyword in query_lower for keyword in self.unit_patterns['ratio']['keywords']):
            data_type = 'ratio'
            unit = 'x'
            value_type = 'ratio'
        # Count detection
        elif any(keyword in query_lower for keyword in self.unit_patterns['count']['keywords']):
            data_type = 'count'
            unit = 'units'
            value_type = 'count'

        # Generate accurate axis titles
        x_axis_title = self._generate_x_axis_title(labels, query_lower, is_time_series)
        y_axis_title = self._generate_y_axis_title(query_lower, data_type, unit)
        chart_title = self._generate_accurate_title(query_lower, data_type, is_time_series)

        return {
            'data_type': data_type,
            'unit': unit,
            'value_type': value_type,
            'x_axis_title': x_axis_title,
            'y_axis_title': y_axis_title,
            'chart_title': chart_title,
            'is_time_series': is_time_series
        }

    def _detect_time_series(self, labels: List[str]) -> bool:
        """Accurately detect time series data"""

        if not labels:
            return False

        labels_str = ' '.join(str(label) for label in labels)

        for pattern, _ in self.time_patterns:
            if re.search(pattern, labels_str, re.IGNORECASE):
                return True

        # Additional checks for common time formats
        time_indicators = ['quarter', 'month', 'year', 'q1', 'q2', 'q3', 'q4', 'fy', 'jan', 'feb', 'mar']
        return any(indicator in labels_str.lower() for indicator in time_indicators)

    def _sort_time_series(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sort time series data accurately"""

        try:
            labels = df['labels'].tolist()

            # Try to convert to datetime
            try:
                df['datetime'] = pd.to_datetime(labels, infer_datetime_format=True)
                df = df.sort_values('datetime')
                df = df.drop('datetime', axis=1)
                return df
            except:
                pass

            # Handle quarterly data (Q1 2024, etc.)
            if any(re.search(r'Q[1-4]', str(label), re.IGNORECASE) for label in labels):
                def quarter_sort_key(label):
                    match = re.search(r'Q([1-4])\s*(\d{4})', str(label), re.IGNORECASE)
                    if match:
                        quarter, year = match.groups()
                        return (int(year), int(quarter))
                    return (0, 0)

                df['sort_key'] = df['labels'].apply(quarter_sort_key)
                df = df.sort_values('sort_key')
                df = df.drop('sort_key', axis=1)
                return df

            # Handle yearly data
            if all(re.search(r'^\d{4}$', str(label)) for label in labels):
                df['year'] = df['labels'].astype(int)
                df = df.sort_values('year')
                df = df.drop('year', axis=1)
                return df

        except Exception as e:
            logger.warning(f"Could not sort time series: {e}")

        return df

    def _generate_x_axis_title(self, labels: List[str], query_lower: str, is_time_series: bool) -> str:
        """Generate accurate X-axis title"""

        if is_time_series:
            if any(re.search(r'Q[1-4]', str(label), re.IGNORECASE) for label in labels):
                return "Quarter"
            elif any(keyword in query_lower for keyword in ['month', 'monthly']):
                return "Month"
            elif any(keyword in query_lower for keyword in ['year', 'yearly', 'annual']):
                return "Year"
            else:
                return "Time Period"

        # Category-based titles
        if any(keyword in query_lower for keyword in ['expense', 'cost', 'spending']):
            return "Expense Category"
        elif any(keyword in query_lower for keyword in ['revenue', 'income', 'sales']):
            return "Revenue Source"
        elif any(keyword in query_lower for keyword in ['department', 'division', 'segment']):
            return "Business Unit"
        elif any(keyword in query_lower for keyword in ['product', 'service']):
            return "Product/Service"
        elif any(keyword in query_lower for keyword in ['region', 'geography', 'location']):
            return "Region"
        else:
            return "Category"

    def _generate_y_axis_title(self, query_lower: str, data_type: str, unit: str) -> str:
        """Generate accurate Y-axis title with proper units"""

        # Determine base metric
        if any(keyword in query_lower for keyword in ['revenue', 'sales']):
            base_title = "Revenue"
        elif any(keyword in query_lower for keyword in ['profit', 'earnings', 'net income']):
            base_title = "Profit"
        elif any(keyword in query_lower for keyword in ['expense', 'cost', 'spending']):
            base_title = "Expenses"
        elif any(keyword in query_lower for keyword in ['margin']):
            base_title = "Margin"
        elif any(keyword in query_lower for keyword in ['ratio']):
            base_title = "Ratio"
        elif any(keyword in query_lower for keyword in ['growth', 'rate']):
            base_title = "Growth Rate"
        elif any(keyword in query_lower for keyword in ['count', 'number', 'quantity']):
            base_title = "Count"
        else:
            base_title = "Value"

        # Add appropriate units
        if data_type == 'currency':
            return f"{base_title} ($ Millions)"
        elif data_type == 'percentage':
            return f"{base_title} (%)"
        elif data_type == 'ratio':
            return f"{base_title} (Ratio)"
        elif data_type == 'count':
            return f"{base_title} (Count)"
        else:
            return base_title

    def _generate_accurate_title(self, query_lower: str, data_type: str, is_time_series: bool) -> str:
        """Generate accurate chart title"""

        # Extract key components
        financial_terms = []
        if 'revenue' in query_lower:
            financial_terms.append('Revenue')
        if 'profit' in query_lower:
            financial_terms.append('Profit')
        if 'expense' in query_lower or 'cost' in query_lower:
            financial_terms.append('Expenses')
        if 'margin' in query_lower:
            financial_terms.append('Margin')
        if 'ratio' in query_lower:
            financial_terms.append('Ratios')

        # Analysis type
        if 'trend' in query_lower or is_time_series:
            analysis_type = "Trend Analysis"
        elif 'compare' in query_lower or 'comparison' in query_lower:
            analysis_type = "Comparison"
        elif 'breakdown' in query_lower or 'distribution' in query_lower:
            analysis_type = "Breakdown"
        else:
            analysis_type = "Analysis"

        # Combine components
        if financial_terms:
            title = f"{' & '.join(financial_terms)} {analysis_type}"
        else:
            title = f"Financial {analysis_type}"

        return title

    async def _determine_optimal_chart_type(self, query: str, data: Dict[str, Any]) -> str:
        """Determine optimal chart type with high accuracy"""

        query_lower = query.lower()
        values = data.get('values', [])
        labels = data.get('labels', [])
        is_time_series = data.get('time_series', False)

        # Time series data -> line chart
        if is_time_series and len(values) > 2:
            return 'line'

        # Explicit chart type requests
        if 'line' in query_lower or 'trend' in query_lower:
            return 'line'
        elif 'bar' in query_lower or 'compare' in query_lower or 'comparison' in query_lower:
            return 'bar'
        elif 'pie' in query_lower or 'breakdown' in query_lower or 'proportion' in query_lower:
            return 'pie'
        elif 'scatter' in query_lower or 'correlation' in query_lower:
            return 'scatter'
        elif 'table' in query_lower:
            return 'table'

        # Data-driven decisions
        num_points = len(values)
        value_type = data.get('value_type', 'numeric')

        # For percentages that sum to ~100, use pie chart
        if value_type == 'percentage' and num_points <= 8:
            total = sum(values)
            if 95 <= total <= 105:  # Allow some tolerance
                return 'pie'

        # For time-based or sequential data, use line chart
        if is_time_series or any(indicator in ' '.join(str(l) for l in labels).lower()
                                for indicator in ['q1', 'q2', 'q3', 'q4', 'quarter', 'month', 'year']):
            return 'line'

        # For categorical comparisons, use bar chart
        if num_points <= 15:
            return 'bar'

        # Default to line for larger datasets
        return 'line'

    async def _create_accurate_chart(self, chart_type: str, data: Dict[str, Any], query: str) -> Optional[Dict[str, Any]]:
        """Create accurate chart with precise formatting"""

        try:
            chart_generators = {
                'bar': self._create_accurate_bar_chart,
                'line': self._create_accurate_line_chart,
                'pie': self._create_accurate_pie_chart,
                'scatter': self._create_accurate_scatter_chart,
                'table': self._create_accurate_table_chart
            }

            generator = chart_generators.get(chart_type, self._create_accurate_bar_chart)

            # Generate both matplotlib and plotly versions for maximum compatibility
            matplotlib_result = await generator(data, 'matplotlib')
            plotly_result = await generator(data, 'plotly')

            return {
                "chart_type": chart_type,
                "title": data['chart_title'],
                "x_axis_title": data['x_axis_title'],
                "y_axis_title": data['y_axis_title'],
                "units": data['unit'],
                "data_points": len(data['values']),
                "matplotlib_chart": matplotlib_result,
                "plotly_chart": plotly_result,
                "description": self._generate_accurate_description(data, chart_type),
                "generation_method": "high_accuracy",
                "labels": data['labels'],
                "values": data['values'],
                "formatted_values": self._format_values_by_type(data['values'], data['value_type'])
            }

        except Exception as e:
            logger.error(f"Error creating accurate {chart_type} chart: {e}")
            return None

    async def _create_accurate_bar_chart(self, data: Dict[str, Any], library: str) -> Dict[str, Any]:
        """Create highly accurate bar chart"""

        labels = data['labels']
        values = data['values']
        title = data['chart_title']
        x_title = data['x_axis_title']
        y_title = data['y_axis_title']

        formatted_values = self._format_values_by_type(values, data['value_type'])

        if library == 'matplotlib':
            fig, ax = plt.subplots(figsize=(12, 8))

            # Determine orientation based on label length
            max_label_length = max(len(str(label)) for label in labels)
            horizontal = max_label_length > 15 or len(labels) > 10

            if horizontal:
                bars = ax.barh(range(len(labels)), values, color=self.color_palettes['financial'][0])
                ax.set_yticks(range(len(labels)))
                ax.set_yticklabels(labels)
                ax.set_xlabel(y_title)
                ax.set_ylabel(x_title)

                # Add value labels
                for i, (bar, formatted_val) in enumerate(zip(bars, formatted_values)):
                    width = bar.get_width()
                    ax.text(width + max(values) * 0.01, bar.get_y() + bar.get_height()/2,
                           formatted_val, ha='left', va='center')
            else:
                bars = ax.bar(range(len(labels)), values, color=self.color_palettes['financial'][0])
                ax.set_xticks(range(len(labels)))
                ax.set_xticklabels(labels, rotation=45 if max_label_length > 10 else 0, ha='right')
                ax.set_xlabel(x_title)
                ax.set_ylabel(y_title)

                # Add value labels
                for bar, formatted_val in zip(bars, formatted_values):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2, height + max(values) * 0.01,
                           formatted_val, ha='center', va='bottom')

            ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
            ax.grid(True, alpha=0.3)
            plt.tight_layout()

            # Convert to base64 for embedding
            buffer = BytesIO()
            plt.savefig(buffer, format='png', bbox_inches='tight', dpi=300)
            buffer.seek(0)
            chart_base64 = base64.b64encode(buffer.getvalue()).decode()
            plt.close()

            return {"type": "matplotlib", "data": chart_base64}

        else:  # plotly
            fig = go.Figure(data=[
                go.Bar(
                    x=labels,
                    y=values,
                    text=formatted_values,
                    textposition='auto',
                    marker_color=self.color_palettes['financial'][0],
                    hovertemplate='<b>%{x}</b><br>%{text}<extra></extra>'
                )
            ])

            fig.update_layout(
                title=dict(text=title, x=0.5, font=dict(size=16)),
                xaxis_title=x_title,
                yaxis_title=y_title,
                showlegend=False,
                height=600,
                margin=dict(l=60, r=60, t=80, b=100)
            )

            return {"type": "plotly", "data": fig.to_json()}

    async def _create_accurate_line_chart(self, data: Dict[str, Any], library: str) -> Dict[str, Any]:
        """Create highly accurate line chart"""

        labels = data['labels']
        values = data['values']
        title = data['chart_title']
        x_title = data['x_axis_title']
        y_title = data['y_axis_title']

        formatted_values = self._format_values_by_type(values, data['value_type'])

        if library == 'matplotlib':
            fig, ax = plt.subplots(figsize=(12, 8))

            ax.plot(range(len(labels)), values, marker='o', linewidth=3, markersize=8,
                   color=self.color_palettes['financial'][0])

            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=45 if len(max(labels, key=len)) > 10 else 0)
            ax.set_xlabel(x_title)
            ax.set_ylabel(y_title)
            ax.set_title(title, fontsize=16, fontweight='bold', pad=20)

            # Add value labels
            for i, (value, formatted_val) in enumerate(zip(values, formatted_values)):
                ax.annotate(formatted_val, (i, value), textcoords="offset points",
                           xytext=(0,10), ha='center')

            ax.grid(True, alpha=0.3)
            plt.tight_layout()

            buffer = BytesIO()
            plt.savefig(buffer, format='png', bbox_inches='tight', dpi=300)
            buffer.seek(0)
            chart_base64 = base64.b64encode(buffer.getvalue()).decode()
            plt.close()

            return {"type": "matplotlib", "data": chart_base64}

        else:  # plotly
            fig = go.Figure(data=[
                go.Scatter(
                    x=labels,
                    y=values,
                    mode='lines+markers',
                    line=dict(width=3, color=self.color_palettes['financial'][0]),
                    marker=dict(size=10),
                    text=formatted_values,
                    hovertemplate='<b>%{x}</b><br>%{text}<extra></extra>'
                )
            ])

            fig.update_layout(
                title=dict(text=title, x=0.5, font=dict(size=16)),
                xaxis_title=x_title,
                yaxis_title=y_title,
                showlegend=False,
                height=600,
                margin=dict(l=60, r=60, t=80, b=100)
            )

            return {"type": "plotly", "data": fig.to_json()}

    async def _create_accurate_pie_chart(self, data: Dict[str, Any], library: str) -> Dict[str, Any]:
        """Create highly accurate pie chart"""

        labels = data['labels']
        values = data['values']
        title = data['chart_title']

        # Group small slices for better readability
        if len(values) > 8:
            sorted_data = sorted(zip(values, labels), reverse=True)
            large_values = sorted_data[:7]
            small_values = sorted_data[7:]

            values = [item[0] for item in large_values]
            labels = [item[1] for item in large_values]

            if small_values:
                values.append(sum(item[0] for item in small_values))
                labels.append('Others')

        formatted_values = self._format_values_by_type(values, data['value_type'])

        if library == 'matplotlib':
            fig, ax = plt.subplots(figsize=(10, 10))

            colors = self.color_palettes['financial'][:len(values)]
            wedges, texts, autotexts = ax.pie(values, labels=labels, autopct='%1.1f%%',
                                            startangle=90, colors=colors)

            ax.set_title(title, fontsize=16, fontweight='bold', pad=20)

            # Enhance text
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')

            plt.tight_layout()

            buffer = BytesIO()
            plt.savefig(buffer, format='png', bbox_inches='tight', dpi=300)
            buffer.seek(0)
            chart_base64 = base64.b64encode(buffer.getvalue()).decode()
            plt.close()

            return {"type": "matplotlib", "data": chart_base64}

        else:  # plotly
            fig = go.Figure(data=[
                go.Pie(
                    labels=labels,
                    values=values,
                    textinfo='label+percent',
                    hovertemplate='<b>%{label}</b><br>Value: %{customdata}<br>Percentage: %{percent}<extra></extra>',
                    customdata=formatted_values
                )
            ])

            fig.update_layout(
                title=dict(text=title, x=0.5, font=dict(size=16)),
                height=600,
                margin=dict(l=60, r=60, t=80, b=60)
            )

            return {"type": "plotly", "data": fig.to_json()}

    async def _create_accurate_scatter_chart(self, data: Dict[str, Any], library: str) -> Dict[str, Any]:
        """Create highly accurate scatter chart"""

        labels = data['labels']
        values = data['values']
        title = data['chart_title']
        y_title = data['y_axis_title']

        x_values = list(range(len(values)))
        formatted_values = self._format_values_by_type(values, data['value_type'])

        if library == 'matplotlib':
            fig, ax = plt.subplots(figsize=(12, 8))

            scatter = ax.scatter(x_values, values, s=100, alpha=0.7,
                               c=self.color_palettes['financial'][0])

            ax.set_xticks(x_values)
            ax.set_xticklabels(labels, rotation=45)
            ax.set_xlabel('Data Points')
            ax.set_ylabel(y_title)
            ax.set_title(title, fontsize=16, fontweight='bold', pad=20)

            # Add value labels
            for i, (x, y, formatted_val) in enumerate(zip(x_values, values, formatted_values)):
                ax.annotate(formatted_val, (x, y), textcoords="offset points",
                           xytext=(0,10), ha='center')

            ax.grid(True, alpha=0.3)
            plt.tight_layout()

            buffer = BytesIO()
            plt.savefig(buffer, format='png', bbox_inches='tight', dpi=300)
            buffer.seek(0)
            chart_base64 = base64.b64encode(buffer.getvalue()).decode()
            plt.close()

            return {"type": "matplotlib", "data": chart_base64}

        else:  # plotly
            fig = go.Figure(data=[
                go.Scatter(
                    x=labels,
                    y=values,
                    mode='markers',
                    marker=dict(size=12, color=self.color_palettes['financial'][0]),
                    text=formatted_values,
                    hovertemplate='<b>%{x}</b><br>%{text}<extra></extra>'
                )
            ])

            fig.update_layout(
                title=dict(text=title, x=0.5, font=dict(size=16)),
                xaxis_title='Data Points',
                yaxis_title=y_title,
                showlegend=False,
                height=600,
                margin=dict(l=60, r=60, t=80, b=100)
            )

            return {"type": "plotly", "data": fig.to_json()}

    async def _create_accurate_table_chart(self, data: Dict[str, Any], library: str) -> Dict[str, Any]:
        """Create highly accurate table"""

        labels = data['labels']
        values = data['values']
        title = data['chart_title']
        x_title = data['x_axis_title']
        y_title = data['y_axis_title']

        formatted_values = self._format_values_by_type(values, data['value_type'])

        if library == 'matplotlib':
            fig, ax = plt.subplots(figsize=(10, max(6, len(labels) * 0.4)))
            ax.axis('tight')
            ax.axis('off')

            table_data = [[label, formatted_val] for label, formatted_val in zip(labels, formatted_values)]

            table = ax.table(cellText=table_data,
                           colLabels=[x_title, y_title],
                           cellLoc='center',
                           loc='center')

            table.auto_set_font_size(False)
            table.set_fontsize(11)
            table.scale(1.2, 2)

            # Style header
            for i in range(2):
                table[(0, i)].set_facecolor('#4472C4')
                table[(0, i)].set_text_props(weight='bold', color='white')

            ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
            plt.tight_layout()

            buffer = BytesIO()
            plt.savefig(buffer, format='png', bbox_inches='tight', dpi=300)
            buffer.seek(0)
            chart_base64 = base64.b64encode(buffer.getvalue()).decode()
            plt.close()

            return {"type": "matplotlib", "data": chart_base64}

        else:  # plotly
            fig = go.Figure(data=[
                go.Table(
                    header=dict(
                        values=[x_title, y_title],
                        fill_color='#4472C4',
                        font=dict(color='white', size=14),
                        align='center'
                    ),
                    cells=dict(
                        values=[labels, formatted_values],
                        fill_color='white',
                        font=dict(size=12),
                        align='center'
                    )
                )
            ])

            fig.update_layout(
                title=dict(text=title, x=0.5, font=dict(size=16)),
                height=max(400, len(labels) * 30 + 100),
                margin=dict(l=60, r=60, t=80, b=60)
            )

            return {"type": "plotly", "data": fig.to_json()}

    def _format_values_by_type(self, values: List[float], value_type: str) -> List[str]:
        """Format values based on their type with high accuracy"""

        if value_type == 'currency':
            return [self._format_currency(val) for val in values]
        elif value_type == 'percentage':
            return [self._format_percentage(val) for val in values]
        elif value_type == 'ratio':
            return [self._format_ratio(val) for val in values]
        elif value_type == 'count':
            return [self._format_count(val) for val in values]
        else:
            return [self._format_numeric(val) for val in values]

    def _format_currency(self, value: float) -> str:
        """Format currency values accurately"""
        if abs(value) >= 1e9:
            return f"${value/1e9:.2f}B"
        elif abs(value) >= 1e6:
            return f"${value/1e6:.2f}M"
        elif abs(value) >= 1e3:
            return f"${value/1e3:.2f}K"
        else:
            return f"${value:.2f}"

    def _format_percentage(self, value: float) -> str:
        """Format percentage values accurately"""
        return f"{value:.1f}%"

    def _format_ratio(self, value: float) -> str:
        """Format ratio values accurately"""
        return f"{value:.2f}x"

    def _format_count(self, value: float) -> str:
        """Format count values accurately"""
        if abs(value) >= 1e6:
            return f"{value/1e6:.1f}M"
        elif abs(value) >= 1e3:
            return f"{value/1e3:.1f}K"
        else:
            return f"{int(value):,}"

    def _format_numeric(self, value: float) -> str:
        """Format generic numeric values"""
        if abs(value) >= 1e6:
            return f"{value/1e6:.2f}M"
        elif abs(value) >= 1e3:
            return f"{value/1e3:.2f}K"
        else:
            return f"{value:.2f}"

    def _generate_accurate_description(self, data: Dict[str, Any], chart_type: str) -> str:
        """Generate accurate chart description"""

        chart_type_descriptions = {
            'bar': 'Categorical comparison chart',
            'line': 'Trend analysis chart' if data.get('time_series') else 'Sequential data chart',
            'pie': 'Proportional distribution chart',
            'scatter': 'Data point correlation chart',
            'table': 'Detailed data table'
        }

        base_desc = chart_type_descriptions.get(chart_type, 'Data visualization')

        return f"{base_desc} showing {len(data['values'])} data points with accurate labeling and {data['unit']} units"

    def _validate_chart_data(self, data: Dict[str, Any]) -> bool:
        """Validate chart data with high accuracy"""

        if not isinstance(data, dict):
            return False

        required_fields = ['labels', 'values']
        for field in required_fields:
            if field not in data:
                logger.error(f"Missing required field: {field}")
                return False

            if not isinstance(data[field], list):
                logger.error(f"Field {field} must be a list")
                return False

            if len(data[field]) == 0:
                logger.error(f"Field {field} cannot be empty")
                return False

        if len(data['labels']) != len(data['values']):
            logger.error("Labels and values must have the same length")
            return False

        # Validate values are numeric
        for i, value in enumerate(data['values']):
            if not isinstance(value, (int, float)) or np.isnan(value) or not np.isfinite(value):
                logger.error(f"Invalid value at index {i}: {value}")
                return False

        return True

    def get_supported_chart_types(self) -> List[str]:
        """Get list of supported chart types"""
        return ['bar', 'line', 'pie', 'scatter', 'table']

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics"""
        return {
            'max_data_points': self.max_data_points,
            'supported_types': len(self.get_supported_chart_types()),
            'optimization_level': 'high_accuracy',
            'libraries': ['matplotlib', 'plotly', 'seaborn'],
            'features': ['precise_labeling', 'accurate_formatting', 'professional_styling', 'dual_library_support']
        }
