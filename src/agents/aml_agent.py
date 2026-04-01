import os
import asyncio
from typing import List, Optional, Literal
from pydantic import BaseModel, Field
from crawl4ai import AsyncWebCrawler, BrowserConfig, CacheMode, CrawlerRunConfig, LLMConfig
from crawl4ai.extraction_strategy import LLMExtractionStrategy

class Location(BaseModel):
    country: Optional[str] = Field(
        default=None,
        description="The country of this specific location."
    )
    city: Optional[str] = Field(
        default=None,
        description="The city of this specific location."
    )
    neighborhood: Optional[str] = Field(
        default=None,
        description="The neighborhood or district of this specific location."
    )
    street: Optional[str] = Field(
        default=None,
        description="The street name and number of this specific location."
    )
    location_type: Optional[Literal["place_of_birth", "residence", "place_of_crime"]] = Field(
        default=None,
        description="Categorizes the location. Must be exactly one of the allowed options."
    )

class PerpetratorInfo(BaseModel):
    full_name: str = Field(
        ..., 
        description="The complete name of the individual accused, suspected, or convicted of the felony."
    )
    aliases: List[str] = Field(
        default_factory=list, 
        description="Any aliases, AKAs, nicknames, or former names associated with the individual."
    )
    age: Optional[int] = Field(
        default=None, 
        description="The age of the individual, if explicitly stated."
    )
    nationalities: List[str] = Field(
        default_factory=list, 
        description="Countries of citizenship or stated nationalities of the individual."
    )
    locations: List[Location] = Field(
        default_factory=list,
        description="A list of all geographic locations associated with the individual. Extract separate records for birthplaces, residences, and crime scenes."
    )
    legal_status: Optional[str] = Field(
        default=None, 
        description="The current legal status of the individual in relation to the crime (e.g., wanted, arrested, indicted, convicted, sentenced)."
    )

class ArticleExtraction(BaseModel):
    article_date: Optional[str] = Field(
        default=None,
        description="The date the article was published."
    )
    perpetrators: List[PerpetratorInfo] = Field(
        default_factory=list,
        description="A list containing the details of every perpetrator mentioned in the article."
    )

extraction_instruction = """
Analyze the provided news article text. Your objective is to extract Personally Identifiable Information (PII) and crime-related details exclusively for the individual(s) identified as the perpetrator, suspect, or convict of the described felonies. 

Strict Rules:
1. Target Isolation: Do not extract information regarding victims, law enforcement officers, judges, journalists, or corporate entities unless the corporate entity is an alias of the perpetrator.
2. No Hallucination: If a specific piece of information (such as age or nationality) is not explicitly stated in the text, leave the field null or empty. Do not infer, calculate, or guess any values.
3. Multiple Subjects: If multiple perpetrators are mentioned, extract the details for each individual separately into the perpetrators list.
"""

extra_args = {"temperature": 0, "top_p": 0.9, "max_tokens": 2000}

# 3. Use the correct model name and pass the wrapper schema
strategy = LLMExtractionStrategy(
    llm_config=LLMConfig(provider="gemini/gemini-2.5-flash-lite", api_token=os.getenv("GOOGLE_API_KEY")), 
    schema=ArticleExtraction.model_json_schema(),
    extraction_type="schema",
    instruction=extraction_instruction,
    extra_args=extra_args
)

crawler_config = CrawlerRunConfig(
    cache_mode=CacheMode.BYPASS,
    word_count_threshold=1,
    page_timeout=80000,
    extraction_strategy=strategy
)

browser_config = BrowserConfig(headless=True)

async def extract_structured_data_using_llm(url: str):
    print(f"Extracting Structured Data from {url}")

    async with AsyncWebCrawler(config=browser_config) as crawler:
        result = await crawler.arun(
            url=url, config=crawler_config
        )
        print(result.extracted_content)
        
        # Asyncio teardown fix
        await asyncio.sleep(0.25)