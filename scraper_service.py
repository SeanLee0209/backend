import os
from dotenv import load_dotenv
from apify_client import ApifyClient

# 1. Load Environment Variables
load_dotenv()

# 2. Get the Token from .env
# Make sure your .env file has a line: APIFY_API_KEY=your_actual_key_here
APIFY_API_KEY = os.getenv("APIFY_API_KEY")

if not APIFY_API_KEY:
    print("CRITICAL ERROR: APIFY_API_KEY not found in .env file.")
    # You might want to handle this gracefully or let it crash to alert you

client = ApifyClient(APIFY_API_KEY)

def get_text_from_url(url):
    """
    Determines which scraper to use based on the URL and returns the text.
    """
    try:
        # 1. FACEBOOK LOGIC
        if "facebook.com" in url:
            run_input = {
                "startUrls": [{"url": url}],
                "resultsLimit": 1,
            }
            # Using 'apify/facebook-posts-scraper'
            run = client.actor("apify/facebook-posts-scraper").call(run_input=run_input)
            
            dataset_items = client.dataset(run["defaultDatasetId"]).list_items().items
            if dataset_items:
                item = dataset_items[0]
                return item.get("postText") or item.get("text") or item.get("content") or ""
            return None

        # 2. INSTAGRAM LOGIC
        elif "instagram.com" in url:
            run_input = {
                "directUrls": [url],
                "resultsLimit": 1, 
            }
            run = client.actor("apify/instagram-scraper").call(run_input=run_input)
            dataset_items = client.dataset(run["defaultDatasetId"]).list_items().items
            if dataset_items:
                item = dataset_items[0]
                return item.get("caption") or item.get("text") or ""
            return None

        # 3. TWITTER / X LOGIC
        elif "twitter.com" in url or "x.com" in url:
            run_input = { "startUrls": [{"url": url}], "tweetsDesired": 1 }
            run = client.actor("quacker/twitter-scraper").call(run_input=run_input)
            dataset_items = client.dataset(run["defaultDatasetId"]).list_items().items
            if dataset_items:
                return dataset_items[0].get("full_text") or dataset_items[0].get("text")
            return None

        # 4. GENERAL WEBSITES
        else:
            run_input = {
                "startUrls": [{"url": url}],
                "maxCrawlingDepth": 0,
                "maxPagesPerCrawl": 1,
            }
            run = client.actor("apify/website-content-crawler").call(run_input=run_input)
            dataset_items = client.dataset(run["defaultDatasetId"]).list_items().items
            if dataset_items:
                return dataset_items[0].get("text", "")
            return None

    except Exception as e:
        print(f"Scraping Error: {e}")
        return None