"""
RSS Feed Indexing System for RAG using Ollama and ChromaDB.

This script fetches financial news from an RSS feed, processes the articles,
and indexes them into ChromaDB for use with RAG (Retrieval-Augmented Generation).

Workflow:
1. Fetches RSS feed from 5paisa financial news source
2. Parses the XML and extracts article titles, descriptions, and links
3. Embeds each article using a local Ollama embedding model (nomic-embed-text)
4. Stores documents and their embeddings in a persistent ChromaDB collection
5. The indexed documents can be queried later for RAG-based question answering

Requires:
- Local Ollama server running with nomic-embed-text model
- ChromaDB for storing document embeddings
- Internet connection to fetch the RSS feed
"""

import chromadb
import re
import requests
import urllib.request
import xml.etree.ElementTree as ET

RSS_URL = "https://www.5paisa.com/rss/news.xml"


def get_embedding(text):
    response = requests.post(
        "http://localhost:11434/api/embeddings",
        json={"model": "nomic-embed-text", "prompt": text},
    )
    response.raise_for_status()
    return response.json()["embedding"]


# Create DB
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="docs")


# Load RSS feed items
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Accept": "application/rss+xml,application/xml;q=0.9,*/*;q=0.8",
}
request = urllib.request.Request(RSS_URL, headers=headers)
with urllib.request.urlopen(request, timeout=20) as response:
    raw = response.read()

raw = raw.lstrip()  # remove any leading whitespace/newlines before XML declaration
if raw.startswith(b"\xef\xbb\xbf"):
    raw = raw[3:]

response_text = raw.decode("utf-8", errors="replace")

if not response_text.lstrip().startswith("<"):
    raise ValueError(
        "Invalid RSS response: does not start with XML content.\n"
        + response_text[:400]
    )
if "xmlns:media" not in response_text and "<rss" in response_text:
    response_text = re.sub(
        r"(<rss[^>]*?)>",
        r"\1 xmlns:media='http://search.yahoo.com/mrss/'>",
        response_text,
        count=1,
    )
try:
    root = ET.fromstring(response_text)
except ET.ParseError as exc:
    raise ValueError(
        "Failed to parse RSS XML. Response head:\n" + response_text[:400]
    ) from exc

channel = root.find("channel")
if channel is None:
    raise ValueError("Invalid RSS feed: missing channel element")

items = []
ids = []
for item in channel.findall("item"):
    title = item.findtext("title", default="").strip()
    description = item.findtext("description", default="").strip()
    link = item.findtext("link", default="").strip()
    guid = item.findtext("guid", default="").strip()
    if title or description:
        content = title
        if description:
            content += "\n" + description
        if link:
            content += f"\nLink: {link}"

        item_id = guid or link or f"rss-{hash(content)}"
        items.append(content)
        ids.append(item_id)

if not items:
    raise ValueError("No RSS items found in feed")

embeddings = [get_embedding(item) for item in items]

collection.add(
    documents=items,
    embeddings=embeddings,
    ids=ids,
)

print(f"Documents indexed: {len(items)} RSS items")
