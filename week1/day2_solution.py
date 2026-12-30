"""
Day 2 homework: summarize a webpage with an open-source model running locally via Ollama.

Usage, from the project root:
    uv run week1/day2_solution.py https://edwarddonner.com
    uv run week1/day2_solution.py https://edwarddonner.com --model llama3.2:1b
"""

import argparse
import sys

import requests
from openai import APIConnectionError, NotFoundError, OpenAI

from scraper import fetch_website_contents

OLLAMA_BASE_URL = "http://localhost:11434/v1"
MODEL = "llama3.2"
DEFAULT_URL = "https://edwarddonner.com"

SYSTEM_PROMPT = """
You are a snarky assistant that analyzes the contents of a website,
and provides a short, snarky, humorous summary, ignoring text that might be navigation related.
Respond in markdown. Do not wrap the markdown in a code block - respond just with the markdown.
"""

USER_PROMPT_PREFIX = """
Here are the contents of a website.
Provide a short summary of this website.
If it includes news or announcements, then summarize these too.

"""

# Ollama exposes an OpenAI-compatible endpoint. The client requires an api_key, but Ollama ignores it.
ollama = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")


def messages_for(website):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT_PREFIX + website},
    ]


def summarize(url, model=MODEL):
    website = fetch_website_contents(url)
    response = ollama.chat.completions.create(model=model, messages=messages_for(website))
    return response.choices[0].message.content


def main():
    parser = argparse.ArgumentParser(description="Summarize a webpage using a local Ollama model")
    parser.add_argument("url", nargs="?", default=DEFAULT_URL, help=f"page to summarize (default: {DEFAULT_URL})")
    parser.add_argument("--model", default=MODEL, help=f"Ollama model to use (default: {MODEL})")
    args = parser.parse_args()

    url = args.url if args.url.startswith(("http://", "https://")) else f"https://{args.url}"

    print(f"Summarizing {url} with {args.model}...\n", file=sys.stderr)
    try:
        print(summarize(url, args.model))
    except requests.RequestException as e:
        sys.exit(f"Could not fetch {url}: {e}")
    except APIConnectionError:
        sys.exit("Could not reach Ollama. Start it with: ollama serve")
    except NotFoundError:
        sys.exit(f"Model not found. Download it with: ollama pull {args.model}")


if __name__ == "__main__":
    main()
