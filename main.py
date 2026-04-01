import os
from dotenv import load_dotenv
import json
import asyncio

from src.agents.aml_agent import extract_structured_data_using_llm


if __name__ == "__main__":
    load_dotenv()
    asyncio.run(
        extract_structured_data_using_llm(
            url="https://tn.com.ar/policiales/2026/03/31/horror-en-merlo-detuvieron-a-un-hombre-por-acosar-a-una-nena-de-7-anos-en-una-panaderia")
        )
