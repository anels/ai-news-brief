import logging
import sys
import os
import re
import json
import time
import concurrent.futures
from datetime import datetime, timedelta, timezone

from relevance_filter import TITLE_GATED_SOURCES, passes_source_ai_filter

sys.path.append(os.path.join(os.path.dirname(__file__), '.'))
from config_loader import ConfigLoader
from user_db import UserDatabase
from vector_store import VectorStore
from content_processor import ContentProcessor
from ai_engine import AIEngine
from fetch_stats import FetchStats
from news_collector import get_news_collector
from reach_content import publication_time, read_entry_content

from browser_utils import _create_browser, _close_browser, _is_playwright_domain, _fetch_article_via_playwright, _check_logins_needed, _ensure_browser_logins, LoginRequiredError
from reddit_fetcher import _fetch_reddit_content, _scrape_reddit_search, _scrape_reddit_subreddit_hot, _is_reddit_keyword_source, _is_reddit_subreddit_source, _extract_subreddit_name
from twitter_fetcher import fetch_twitter_posts
from github_fetcher import fetch_github_trending, is_github_trending_source
from hackernews_fetcher import _fetch_hackernews_content
from youtube_fetcher import _fetch_youtube_content


BROAD_EDITORIAL_SOURCES = TITLE_GATED_SOURCES


def _passes_broad_source_ai_filter(source_name, title):
    """Backward-compatible wrapper around the shared relevance gate."""
    return passes_source_ai_filter(source_name, title)


def _is_first_party_source(source):
    """Return whether a configured source represents its subject directly."""
    description = (source.get('description') or '').lower()
    return (
        '[first_party]' in description
        or description.startswith('official ')
        or ' first-party ' in f' {description} '
    )


def _article_url_already_processed(user_db, url, is_first_party):
    """Allow failed first-party ingests to retry until an article is stored."""
    if is_first_party:
        return user_db.get_article_by_url(url) is not None
    return user_db.article_url_exists(url)


def cleanup_old_articles():
    """Apply configured retention while allowing permanent article history."""
    logging.info("Starting Old Articles Cleanup...")
    
    config = ConfigLoader.get_instance()
    cleanup_config = config.get('cleanup', {})
    retention_days = cleanup_config.get('article_retention_days', 90)
    tag_stats_retention_days = cleanup_config.get('tag_stats_retention_days', 90)

    user_db = UserDatabase()
    if retention_days > 0:
        vector_store = VectorStore()

        # First collect the ids of the articles to delete
        expired_ids = user_db.get_expired_article_ids(retention_days)

        # Delete the expired articles from the database
        deleted_count = user_db.cleanup_old_articles(retention_days)

        # Delete their vectors from the vector store in sync
        if expired_ids:
            vector_store.delete_articles(expired_ids)
            logging.info(f"Synced vector store: deleted {len(expired_ids)} vectors")

        logging.info(f"Cleaned up {deleted_count} old articles (retention: {retention_days} days)")
    else:
        logging.info("Article retention is permanent; skipping article, URL, and vector cleanup")

    # Clean up expired hot-tag statistics
    user_db.cleanup_old_tag_stats(tag_stats_retention_days)

def _process_single_entry(entry, sources, source_map, user_db, ai_engine, vector_store,
                           fetch_stats, min_upvotes, min_comments, cutoff_date,
                           fetching_config, browser_page=None, browser_context=None,
                           reddit_fetched_counter=None, youtube_fetched_counter=None,
                           twitter_fetched_counter=None, counter_lock=None, processed_lock=None,
                           is_interactive=False,
                           discussion_cutoff_date=None, discussion_update_cutoff=None,
                           discussion_too_new_cutoff=None,
                           log_prefix: str = '', collector=None):
    """
    Processes one entry: content fetch -> dedup -> LLM summary -> store.
    
    Returns:
        1 if the article was successfully processed and stored, 0 otherwise.
    """
    import time
    import random
    from lsh_dedup import compute_simhash
    
    title = entry['title']
    url = entry['link']
    
    # Fetch the current entry's RSS source info
    entry_source_id = entry.get('source_id')
    if not entry_source_id:
        for s in sources:
            if s['name'] == entry.get('source'):
                entry_source_id = s['id']
                break
    
    rss_info = source_map.get(entry_source_id, {})
    is_first_party = _is_first_party_source(rss_info)
    rss_url = rss_info.get('url', 'unknown')
    _rss_desc = rss_info.get('description') or ''
    _rss_name = rss_info.get('name') or ''
    if _rss_desc and _rss_name:
        rss_desc = f"{_rss_desc} [{_rss_name}]"
    else:
        rss_desc = _rss_desc or _rss_name or 'Unknown Source'

    # One log prefix everywhere: when the caller passes none, build it from rss_desc
    if not log_prefix:
        log_prefix = f"[desc={rss_desc}] "

    logging.debug(f"{log_prefix}Processing entry: {title[:80]}  ->  {url}")

    if not _passes_broad_source_ai_filter(_rss_name, title):
        logging.info(f"{log_prefix}Skipping broad-feed story without a registered Polyemergence field signal in the title: {title}")
        fetch_stats.record_skip(rss_url, rss_desc, 'broad_feed_not_relevant')
        return 0

    # URL Deduplication
    # HN posts: use comments_url as canonical URL for dedup (topic_url is only for content fetching)
    dedup_url = entry['comments_url'] if entry.get('is_hackernews') and entry.get('comments_url') else url
    if _article_url_already_processed(user_db, dedup_url, is_first_party):
        logging.debug(f"{log_prefix}Skipping processed URL: {dedup_url}")
        fetch_stats.record_skip(rss_url, rss_desc, 'url_exists')
        return 0
    
    # Filter by published date (with source-specific logic)
    published_at = entry.get('published_at')
    if published_at:
        try:
            if isinstance(published_at, str):
                pub_date = publication_time(published_at)
            elif isinstance(published_at, datetime):
                pub_date = published_at if published_at.tzinfo else published_at.replace(tzinfo=timezone.utc)
            else:
                pub_date = None
            
            if pub_date:
                is_hn = entry.get('is_hackernews')
                is_reddit = entry.get('is_reddit')
                is_hf_papers = entry.get('is_hf_papers')

                if is_hf_papers:
                    # HF Daily Papers API already returns only the latest curated
                    # batch, so accept whatever it returns regardless of pub date.
                    pass
                elif is_hn:
                    # HackerNews: the RSS returns recently updated posts, so checking pubDate within N days is enough
                    effective_cutoff = discussion_cutoff_date or cutoff_date
                    if pub_date < effective_cutoff:
                        logging.debug(f"{log_prefix}Skipping old HN article (published: {published_at}): {title}")
                        fetch_stats.record_skip(rss_url, rss_desc, 'old_article')
                        return 0
                elif is_reddit:
                    # Reddit: pubDate within N days + updated within 24h + posted at least 6h ago
                    effective_cutoff = discussion_cutoff_date or cutoff_date
                    if pub_date < effective_cutoff:
                        logging.debug(f"{log_prefix}Skipping old Reddit article (published: {published_at}): {title}")
                        fetch_stats.record_skip(rss_url, rss_desc, 'old_article')
                        return 0
                    # Check whether updated_at falls in the given window
                    if discussion_update_cutoff:
                        updated_at = entry.get('updated_at')
                        if updated_at:
                            upd_date = None
                            for fmt in ['%Y-%m-%dT%H:%M:%S', '%Y-%m-%d %H:%M:%S']:
                                try:
                                    upd_date = datetime.strptime(updated_at[:19], fmt).replace(tzinfo=timezone.utc)
                                    break
                                except ValueError:
                                    continue
                            if upd_date and upd_date < discussion_update_cutoff:
                                logging.debug(f"{log_prefix}Skipping Reddit article (updated too old: {updated_at}): {title}")
                                fetch_stats.record_skip(rss_url, rss_desc, 'reddit_update_old')
                                return 0
                    # Filter out posts that are too fresh (too few comments)
                    if discussion_too_new_cutoff and pub_date > discussion_too_new_cutoff:
                        logging.debug(f"{log_prefix}Skipping too-new Reddit article (published: {published_at}): {title}")
                        fetch_stats.record_skip(rss_url, rss_desc, 'reddit_too_new')
                        return 0
                else:
                    # Other sources: keep the original logic
                    if pub_date < cutoff_date:
                        logging.debug(f"{log_prefix}Skipping old article (published: {published_at}): {title}")
                        fetch_stats.record_skip(rss_url, rss_desc, 'old_article')
                        return 0
        except Exception as e:
            logging.warning(f"{log_prefix}Failed to parse published_at '{published_at}': {e}")
    
    source_id = entry_source_id
    if not source_id:
        logging.warning(f"{log_prefix}Could not find source_id for entry: {title}")
        fetch_stats.record_skip(rss_url, rss_desc, 'no_source_id')
        return 0

    # Content Extraction
    logging.info(f"{log_prefix}Fetching content from: {url}")
    
    discussion_importance_score = None
    
    # Rate limiting configs (per source type)
    discussion_cfg = fetching_config.get('discussion', {})
    reddit_cfg = fetching_config.get('reddit', {})
    twitter_cfg = fetching_config.get('twitter', {})
    youtube_cfg = fetching_config.get('youtube', {})
    reddit_max_per_run = reddit_cfg.get('max_per_run', 10)
    reddit_delay_min = discussion_cfg.get('post_delay_min', 3)
    reddit_delay_max = discussion_cfg.get('post_delay_max', 8)
    youtube_max_per_run = youtube_cfg.get('max_per_run', 10)
    youtube_delay_min = youtube_cfg.get('delay_min', 30)
    youtube_delay_max = youtube_cfg.get('delay_max', 60)
    twitter_max_per_run = twitter_cfg.get('max_per_run', 50)
    
    if getattr(collector, 'backend', None) == 'agent_reach':
        if entry.get('is_youtube'):
            with counter_lock:
                if youtube_fetched_counter[0] >= youtube_max_per_run:
                    fetch_stats.record_skip(rss_url, rss_desc, 'youtube_limit')
                    return 0
                delay = random.uniform(youtube_delay_min, youtube_delay_max) if youtube_fetched_counter[0] else 0
                youtube_fetched_counter[0] += 1
            if delay:
                time.sleep(delay)
        full_text, read_backend, read_error = read_entry_content(collector, entry, first_party=is_first_party)
        if read_error:
            fetch_stats.record_failure(rss_url, rss_desc, read_error)
            logging.warning('%sPublic read stopped (%s); no legacy fallback', log_prefix, read_error)
            return 0
        publication = publication_time(entry.get('published_at'))
        if not publication or publication > datetime.now(timezone.utc) + timedelta(minutes=5):
            fetch_stats.record_skip(rss_url, rss_desc, 'missing_or_invalid_source_date')
            return 0
        if publication < cutoff_date and not entry.get('is_hf_papers'):
            fetch_stats.record_skip(rss_url, rss_desc, 'old_article')
            return 0
        logging.info('%sCollector=agent_reach discovery=%s read=%s published=%s',
                     log_prefix, entry.get('discovery_backend'), read_backend, entry['published_at'])
    elif entry.get('is_hackernews') and entry.get('comments_url'):
        full_text, discussion_importance_score, points, hn_comments = _fetch_hackernews_content(url, entry['comments_url'], page=browser_page, log_prefix=log_prefix)
        # Switch to comments_url as canonical URL from here on
        url = entry['comments_url']
        if not full_text:
            logging.warning(f"{log_prefix}Failed to extract HN content. Skipping. URL: {url}")
            fetch_stats.record_failure(rss_url, rss_desc, 'hn_extract_failed')
            return 0
        if points < min_upvotes or hn_comments < min_comments:
            # Record with delayed re-fetch based on engagement gap
            gap_ratio = 1 - max(
                points / max(min_upvotes, 1),
                hn_comments / max(min_comments, 1)
            )
            gap_ratio = max(0.0, min(1.0, gap_ratio))
            discussion_min_age_hours = discussion_cfg.get('min_age_hours', 2)
            delay_hours = discussion_min_age_hours + gap_ratio * 6
            next_fetch_at = datetime.now(timezone.utc) + timedelta(hours=delay_hours)
            user_db.record_fetched_url(url, source_id, next_fetch_at=next_fetch_at)
            logging.info(f"{log_prefix}Skipping HN post (points={points}, comments={hn_comments}) below threshold, next_fetch_at={next_fetch_at.strftime('%m-%d %H:%M')}: {title}")
            fetch_stats.record_skip(rss_url, rss_desc, 'hn_low_engagement')
            return 0
    elif entry.get('is_reddit'):
        with counter_lock:
            current_count = reddit_fetched_counter[0]
            if current_count >= reddit_max_per_run:
                logging.info(f"{log_prefix}Reached Reddit limit ({reddit_max_per_run}), skipping. URL: {url}")
                fetch_stats.record_skip(rss_url, rss_desc, 'reddit_limit')
                return 0
            if current_count > 0:
                delay = random.uniform(reddit_delay_min, reddit_delay_max)
                logging.info(f"{log_prefix}Waiting {delay:.1f}s before next Reddit request...")
                # Sleep after releasing the lock, so other threads are not blocked
            else:
                delay = 0
            reddit_fetched_counter[0] += 1

        if delay > 0:
            time.sleep(delay)

        full_text, discussion_importance_score, reddit_upvotes, reddit_comments = _fetch_reddit_content(url, page=browser_page, is_interactive=is_interactive, log_prefix=log_prefix)

        if not full_text:
            logging.warning(f"{log_prefix}Failed to extract Reddit content. Skipping. URL: {url}")
            fetch_stats.record_failure(rss_url, rss_desc, 'reddit_extract_failed')
            return 0
        # Entries fetched straight from the search page already passed the threshold there, skipping the detail-page second comparison
        if entry.get('_pre_filtered'):
            pass
        elif reddit_upvotes < min_upvotes or reddit_comments < min_comments:
            # Record with delayed re-fetch based on engagement gap
            gap_ratio = 1 - max(
                reddit_upvotes / max(min_upvotes, 1),
                reddit_comments / max(min_comments, 1)
            )
            gap_ratio = max(0.0, min(1.0, gap_ratio))
            discussion_min_age_hours = discussion_cfg.get('min_age_hours', 2)
            delay_hours = discussion_min_age_hours + gap_ratio * 6
            next_fetch_at = datetime.now(timezone.utc) + timedelta(hours=delay_hours)
            user_db.record_fetched_url(url, source_id, next_fetch_at=next_fetch_at)
            logging.info(f"{log_prefix}Skipping Reddit post (upvotes={reddit_upvotes}, comments={reddit_comments}) below threshold, next_fetch_at={next_fetch_at.strftime('%m-%d %H:%M')}: {title}")
            fetch_stats.record_skip(rss_url, rss_desc, 'reddit_low_engagement')
            return 0
    elif entry.get('is_youtube'):
        with counter_lock:
            current_count = youtube_fetched_counter[0]
            if current_count >= youtube_max_per_run:
                logging.info(f"{log_prefix}Reached YouTube limit ({youtube_max_per_run}), skipping. URL: {url}")
                fetch_stats.record_skip(rss_url, rss_desc, 'youtube_limit')
                return 0
            if current_count > 0:
                delay = random.uniform(youtube_delay_min, youtube_delay_max)
                logging.info(f"{log_prefix}Waiting {delay:.1f}s before next YouTube request...")
            else:
                delay = 0
            youtube_fetched_counter[0] += 1

        if delay > 0:
            time.sleep(delay)

        full_text, video_id = _fetch_youtube_content(url, page=browser_page, browser_context=browser_context, log_prefix=log_prefix)

        if not full_text:
            from bs4 import BeautifulSoup
            publisher_description = BeautifulSoup(entry.get('summary') or '', 'html.parser').get_text(' ', strip=True)
            if len(publisher_description) >= 300:
                full_text = (
                    "Publisher-supplied video description (not a verbatim transcript). "
                    "Treat attributed claims as the publisher's summary unless directly quoted below:\n\n"
                    f"{publisher_description}"
                )
                logging.info(
                    f"{log_prefix}YouTube subtitles unavailable; using publisher description "
                    f"({len(publisher_description)} chars): {title}"
                )
            else:
                logging.info(f"{log_prefix}Skipping YouTube video without usable subtitles or description: {title}")
                fetch_stats.record_skip(rss_url, rss_desc, 'youtube_no_content')
                return 0
    elif entry.get('is_twitter'):
        with counter_lock:
            if twitter_fetched_counter:
                current_count = twitter_fetched_counter[0]
                if current_count >= twitter_max_per_run:
                    logging.info(f"{log_prefix}Reached Twitter limit ({twitter_max_per_run}), skipping. URL: {url}")
                    fetch_stats.record_skip(rss_url, rss_desc, 'twitter_limit')
                    return 0
                twitter_fetched_counter[0] += 1

        # Prefer the browser to fetch the full post + replies
        if browser_page is not None:
            try:
                tweet_text, tweet_title, tweet_pub, tweet_last_reply = _fetch_tweet_content(browser_page, url, log_prefix=log_prefix)
                if tweet_text:
                    full_text = tweet_text
                    logging.info(f"{log_prefix}Extracted Twitter content via Playwright ({len(full_text)} chars).")
                else:
                    full_text = None
            except Exception as e:
                logging.warning(f"{log_prefix}Playwright fetch failed for RSS entry, falling back to RSS: {e}")
                full_text = None
        else:
            full_text = None

        # Fallback: extract plain text from the RSS summary
        if not full_text:
            from bs4 import BeautifulSoup
            raw_html = entry.get('summary', '')
            if '<' in raw_html and '>' in raw_html:
                soup = BeautifulSoup(raw_html, 'html.parser')
                for script in soup(["script", "style"]):
                    script.decompose()
                full_text = soup.get_text(separator='\n\n', strip=True)
            else:
                full_text = raw_html

        if not full_text:
            logging.warning(f"{log_prefix}Failed to extract Twitter content. Skipping. URL: {url}")
            fetch_stats.record_failure(rss_url, rss_desc, 'twitter_extract_failed')
            return 0
        if browser_page is None:
            logging.info(f"{log_prefix}Extracted Twitter content from RSS feed (no browser available).")
    elif _is_playwright_domain(url, fetching_config):
        full_text = _fetch_article_via_playwright(url, page=browser_page, log_prefix=log_prefix)
        if not full_text:
            logging.warning(f"{log_prefix}Failed to extract Playwright content. Skipping. URL: {url}")
            fetch_stats.record_failure(rss_url, rss_desc, 'playwright_extract_failed')
            return 0
    else:
        full_text = ContentProcessor.fetch_and_extract(url)
        if not full_text:
            # Official HTML adapters have already fetched and validated the
            # publisher page. Dynamic layouts sometimes defeat trafilatura on
            # the second request, so first-party sources may fall back to the
            # readable <article>/<main> text captured from that official page.
            # This is intentionally unavailable to media and discussion feeds.
            official_text = (entry.get('official_content') or '').strip()
            if is_first_party and len(official_text) >= 160:
                full_text = official_text
                logging.info(
                    f"{log_prefix}Using publisher-page text captured by the "
                    f"official adapter ({len(full_text)} chars): {title}"
                )
            else:
                logging.warning(f"{log_prefix}Failed to extract content. Skipping. URL: {url}")
                fetch_stats.record_failure(rss_url, rss_desc, 'content_extract_failed')
                return 0
    
    # LSH Deduplication
    # Do not permanently consume an otherwise valid URL if hashing fails.
    content_hash = compute_simhash(full_text)
    user_db.record_fetched_url(url, source_id)
    similar_article = user_db.get_similar_article(content_hash)
    if similar_article:
        logging.warning(f"{log_prefix}Skipping duplicate content (LSH): {title}")
        logging.warning(f"{log_prefix}  [Current] {title} - {url}")
        logging.warning(f"{log_prefix}  [Duplicate] {similar_article['title']} - {similar_article['url']}")
        fetch_stats.record_skip(rss_url, rss_desc, 'lsh_duplicate')
        return 0
    
    # Get category from RSS source
    source_category = None
    source_importance_score = 0
    for s in sources:
        if s['id'] == source_id:
            source_category = s.get('category')
            source_importance_score = s.get('importance_score', 0)
            break
    
    # Summarization
    logging.info(f"{log_prefix}Summarizing content: {title[:50]}... (category: {source_category})")
    summary_en, summary_zh, long_summary_en, long_summary_zh, ai_importance_score, tags, title_en, title_zh, content_category, china_blocked, method_scores = ai_engine.summarize_content(full_text, title=title, category=source_category)

    if china_blocked:
        logging.warning(f"{log_prefix}China compliance blocked. Skipping. URL: {url}")
        fetch_stats.record_skip(rss_url, rss_desc, 'china_blocked')
        return 0

    # Domain-relevance hard filter: AI or biotech must be the core topic, otherwise drop outright.
    if ai_importance_score == 0:
        logging.info(f"{log_prefix}Outside registered Polyemergence fields (score=0). Skipping. URL: {url}")
        fetch_stats.record_skip(rss_url, rss_desc, 'not_editorially_relevant')
        return 0

    # Aliyun Content Safety second-pass filter (same rules as the mail review, so SMTP never rejects the whole email)
    from compliance_filter import check_summary
    _safe, _labels = check_summary(title_en, title_zh, summary_en, summary_zh,
                                   long_summary_en, long_summary_zh)
    if not _safe:
        logging.warning(f"{log_prefix}Aliyun Green blocked [{_labels}]. Skipping. URL: {url}")
        fetch_stats.record_skip(rss_url, rss_desc, 'aliyun_green_blocked')
        return 0

    # Summary-completeness bar (items still missing after the retry-completion pass are dropped, counted as incomplete_summary in the report):
    # both bilingual short summaries are required; the long summary is required only when the source is long enough (>=1000 chars, matching the prompt threshold).
    long_required = len(full_text) >= 1000
    missing = []
    if not (summary_en or '').strip():
        missing.append('summary_en')
    if not (summary_zh or '').strip():
        missing.append('summary_zh')
    if long_required:
        if not (long_summary_en or '').strip():
            missing.append('long_summary_en')
        if not (long_summary_zh or '').strip():
            missing.append('long_summary_zh')
    if missing:
        logging.warning(f"{log_prefix}Incomplete summary, missing {missing}. Skipping. URL: {url}")
        fetch_stats.record_failure(rss_url, rss_desc, 'incomplete_summary')
        return 0

    # Compute the LLM input/output character counts
    llm_input_chars = min(len(full_text), 8000)
    llm_output_chars = len(summary_en) + len(summary_zh) + len(long_summary_en) + len(long_summary_zh) + len(title_en) + len(title_zh)
    
    # Importance follows the editorial Method only. Source authority and public
    # attention are exposed separately as confidence and momentum.
    importance_score = ai_importance_score
    method_scores['confidence'] = round(method_scores['confidence'] * 0.65 + source_importance_score * 0.35)
    if discussion_importance_score is not None:
        method_scores['momentum'] = int(discussion_importance_score)

    logging.info(
        f"{log_prefix} -> Method: signal={method_scores['signal']}, structure={method_scores['structure']}, "
        f"consequence={method_scores['consequence']}, importance={importance_score}, "
        f"confidence={method_scores['confidence']}, momentum={method_scores['momentum']}"
    )
    
    # Configure prefix for discussion articles
    discussion_prefix_en = ""
    discussion_prefix_zh = ""
    if entry.get('is_hackernews'):
        discussion_prefix_en = f"[{points} upvotes/{hn_comments} comments] "
        discussion_prefix_zh = f"[{points}赞/{hn_comments}评] "
    elif entry.get('is_reddit'):
        discussion_prefix_en = f"[{reddit_upvotes} upvotes/{reddit_comments} comments] "
        discussion_prefix_zh = f"[{reddit_upvotes}赞/{reddit_comments}评] "
        
    final_summary_en = f"{discussion_prefix_en}{summary_en}" if summary_en else summary_en
    final_summary_zh = f"{discussion_prefix_zh}{summary_zh}" if summary_zh else summary_zh
    
    # Storage
    article_data = {
        'rss_source_id': source_id,
        'title': title,
        'title_en': title_en,
        'title_zh': title_zh,
        'url': url,
        'summary_en': final_summary_en,
        'summary_zh': final_summary_zh,
        'long_summary_en': long_summary_en,
        'long_summary_zh': long_summary_zh,
        'category': content_category,
        'importance_score': importance_score,
        'signal_score': method_scores['signal'],
        'structure_score': method_scores['structure'],
        'consequence_score': method_scores['consequence'],
        'confidence_score': method_scores['confidence'],
        'momentum_score': method_scores['momentum'],
        'tags': tags,
        'content_hash': content_hash,
        'published_at': entry['published_at'],
        'source_published_at': entry['published_at'],
    }

    # Vector DB semantic deduplication. A first-party announcement is allowed
    # to replace an earlier media version of the same event while retaining the
    # existing article id and archive URL.
    similar_articles = vector_store.find_similar_articles(
        summary=summary_en or summary_zh,
        tags=tags,
        threshold=0.85,
        limit=1
    )
    if similar_articles:
        dup = similar_articles[0]
        first_party_names = {
            source.get('name') for source in sources
            if _is_first_party_source(source)
        }
        duplicate_source = (dup.get('metadata') or {}).get('source', '')
        if (
            is_first_party
            and duplicate_source not in first_party_names
            and user_db.replace_article_with_first_party(dup['id'], article_data)
        ):
            source_name = next(
                (s['name'] for s in sources if s['id'] == source_id), ''
            )
            vector_store.delete_article(dup['id'])
            vector_store.add_article(
                article_id=dup['id'],
                summary=summary_en or summary_zh,
                tags=tags,
                source=source_name,
                category=source_category or 'news'
            )
            logging.info(
                "%sPromoted duplicate article %s to first-party source %s",
                log_prefix, dup['id'], source_name
            )
            fetch_stats.record_success(
                rss_url, rss_desc, llm_input_chars, llm_output_chars
            )
            return 1
        logging.warning(f"{log_prefix}Skipping semantic duplicate (similarity={dup['similarity']:.3f}): {title}")
        logging.warning(f"{log_prefix}  [Duplicate of] article_id={dup['id']}")
        fetch_stats.record_skip(rss_url, rss_desc, 'vector_duplicate')
        return 0

    article_id = user_db.add_article(article_data)

    # Write into the vector store
    if article_id:
        source_name = next((s['name'] for s in sources if s['id'] == source_id), '')
        vector_store.add_article(
            article_id=article_id,
            summary=summary_en or summary_zh,
            tags=tags,
            source=source_name,
            category=source_category or 'news'
        )

    # Record the success statistics
    fetch_stats.record_success(rss_url, rss_desc, llm_input_chars, llm_output_chars)
    return 1

def _fetch_and_process_source(source: dict, rss_fetcher, sources, source_map,
                               user_db, ai_engine, vector_store, fetch_stats,
                               min_upvotes, min_comments, cutoff_date, fetching_config,
                               browser_page, browser_context,
                               reddit_fetched_counter, youtube_fetched_counter,
                               twitter_fetched_counter, counter_lock, is_interactive=False,
                               discussion_cutoff_date=None, discussion_update_cutoff=None,
                               discussion_too_new_cutoff=None):
    """
    For a single RSS source: pull the list only when its turn comes (list fetch), then process its entries serially.
    Reddit keyword search sources do not go through RSS (search.rss has no score/comments), scraping the search page directly instead.
    """
    sid = source['id']
    desc = source.get('description') or source.get('name', '')
    name = source.get('name', f'source_{sid}')
    url = source.get('url', '')
    _raw_desc = source.get('description') or ''
    if _raw_desc and name:
        stats_desc = f"{_raw_desc} [{name}]"
    else:
        stats_desc = _raw_desc or name or 'Unknown Source'
    log_prefix = f"[desc={desc}] "

    # 1) Pull the source's entries
    if getattr(rss_fetcher, 'backend', None) == 'agent_reach' and (
            _is_reddit_keyword_source(source) or _is_reddit_subreddit_source(source)):
        fetch_stats.record_skip(url, stats_desc, 'reach_social_not_configured')
        return 0
    if _is_reddit_keyword_source(source):
        if browser_page is None:
            logging.warning(f"{log_prefix}Reddit keyword search needs browser, but none available; skipping")
            return 0
        keyword = (source.get('description') or '')[len('keyword '):].strip()
        if not keyword:
            logging.warning(f"{log_prefix}Empty keyword in description; skipping")
            return 0
        max_posts = fetching_config.get('reddit', {}).get('max_posts_per_keyword', 10)
        try:
            entries = _scrape_reddit_search(
                browser_page, keyword, log_prefix,
                min_upvotes, min_comments, max_posts,
                source_id=sid, source_name=name,
                user_db=user_db, is_interactive=is_interactive
            )
        except LoginRequiredError:
            raise
        except Exception as exc:
            logging.error(f"{log_prefix}Reddit search scrape failed: {exc}", exc_info=True)
            fetch_stats.record_failure(url, stats_desc, 'reddit_search_failed')
            return 0
        logging.info(f"{log_prefix}Reddit search returned {len(entries)} qualifying posts; will fetch each post detail page sequentially")
    elif _is_reddit_subreddit_source(source):
        if browser_page is None:
            logging.warning(f"{log_prefix}Reddit subreddit hot needs browser, but none available; skipping")
            return 0
        subreddit = _extract_subreddit_name(url)
        if not subreddit:
            logging.warning(f"{log_prefix}Could not extract subreddit name from URL: {url}")
            return 0
        max_posts = fetching_config.get('reddit', {}).get('max_posts_per_keyword', 10)
        try:
            entries = _scrape_reddit_subreddit_hot(
                browser_page, subreddit, log_prefix,
                min_upvotes, min_comments, max_posts,
                source_id=sid, source_name=name,
                user_db=user_db, is_interactive=is_interactive
            )
        except LoginRequiredError:
            raise
        except Exception as exc:
            logging.error(f"{log_prefix}Reddit subreddit hot scrape failed: {exc}", exc_info=True)
            fetch_stats.record_failure(url, stats_desc, 'reddit_subreddit_failed')
            return 0
        logging.info(f"{log_prefix}Reddit subreddit hot returned {len(entries)} qualifying posts; will fetch each post detail page sequentially")
    else:
        feed_config = {**source, 'url': url, 'name': name, 'id': sid, 'description': desc}
        logging.info(f"{log_prefix}Fetching RSS list...")
        result = rss_fetcher.parse_feed(feed_config)
        if result.get('error'):
            fetch_stats.record_failure(url, stats_desc, result['error'])
            logging.warning(f"{log_prefix}RSS source failed: [{result['error']}] {url}")
            return 0
        entries = result.get('entries', [])
        # Some maintained or generated RSS feeds are ordered oldest-first.
        # Always curate the newest item instead of trusting provider order.
        entries.sort(key=lambda entry: entry.get('published_at') or '', reverse=True)
        # Filter broad newsrooms before applying the per-source item cap. If we
        # slice first, three newer non-AI corporate posts can hide a first-party
        # model or accelerator announcement further down the same feed.
        if name in BROAD_EDITORIAL_SOURCES:
            entries = [
                entry for entry in entries
                if _passes_broad_source_ai_filter(name, entry.get('title', ''))
            ]
        # Compatible with the old case of a user configuring reddit.com/search.rss by hand
        if 'reddit.com/search.rss' in url:
            max_posts = fetching_config.get('reddit', {}).get('max_posts_per_keyword', 10)
            entries = entries[:max_posts]
        else:
            category_overrides = fetching_config.get('max_entries_per_source_by_category', {})
            source_category = str(source.get('category') or '').strip().lower()
            max_entries_per_source = max(1, category_overrides.get(
                source_category, fetching_config.get('max_entries_per_source', 3)
            ))
            entries = entries[:max_entries_per_source]
        logging.info(f"{log_prefix}Fetched {len(entries)} entries from RSS")

    # 2) Process the entries serially
    count = 0
    for entry in entries:
        try:
            count += _process_single_entry(
                entry, sources, source_map, user_db, ai_engine, vector_store,
                fetch_stats, min_upvotes, min_comments, cutoff_date, fetching_config,
                browser_page=browser_page,
                browser_context=browser_context,
                reddit_fetched_counter=reddit_fetched_counter,
                youtube_fetched_counter=youtube_fetched_counter,
                twitter_fetched_counter=twitter_fetched_counter,
                counter_lock=counter_lock,
                is_interactive=is_interactive,
                discussion_cutoff_date=discussion_cutoff_date,
                discussion_update_cutoff=discussion_update_cutoff,
                discussion_too_new_cutoff=discussion_too_new_cutoff,
                log_prefix=log_prefix,
                collector=rss_fetcher,
            )
        except LoginRequiredError:
            raise
        except Exception as exc:
            fetch_stats.record_failure(url, stats_desc, 'entry_processing_error')
            logging.error(f"{log_prefix}Error processing entry '{entry.get('title', 'unknown')}': {exc}", exc_info=True)

    user_db.update_rss_source_fetch_time(sid)
    logging.info(f"{log_prefix}Finished source: {count} articles processed")
    return count

def _process_browser_group(group_name, group_sources, rss_fetcher, sources, source_map,
                            user_db, ai_engine, vector_store, fetch_stats,
                            min_upvotes, min_comments, cutoff_date, fetching_config,
                            reddit_fetched_counter, youtube_fetched_counter,
                            twitter_fetched_counter, counter_lock,
                            discussion_cutoff_date=None, discussion_update_cutoff=None,
                            discussion_too_new_cutoff=None):
    """
    Processes one platform group (reddit / youtube / other)'s browser sources in its own thread.
    - Starts an independent Playwright instance and user_data_dir, avoiding shared greenlet / Chrome locks across threads.
    - Strictly serial within a group: each source = "fetch the list + process entries serially", throttled by the reddit/youtube delay.
    """
    if not group_sources:
        return 0

    logging.info(f"[BrowserGroup:{group_name}] Starting with {len(group_sources)} source(s)")

    has_reddit = (group_name == 'reddit')
    has_youtube = (group_name == 'youtube')

    def _launch_browser_safe(visible=False):
        try:
            return _create_browser(force_visible=visible, profile_name=group_name)
        except Exception as e:
            logging.warning(f"[BrowserGroup:{group_name}] Failed to launch browser (visible={visible}): {e}")
            return None, None, None

    browser_playwright, browser_context, browser_page = _launch_browser_safe(visible=False)
    is_interactive_mode = False

    if browser_context and browser_page:
        needs_login = _check_logins_needed(browser_context, has_reddit, has_youtube)
        if needs_login:
            logging.info(f"[BrowserGroup:{group_name}] Login cookies missing — relaunching visible...")
            _close_browser(browser_playwright, browser_context)
            browser_playwright, browser_context, browser_page = _launch_browser_safe(visible=True)
            is_interactive_mode = True
            if browser_context and browser_page:
                _ensure_browser_logins(browser_context, browser_page, has_reddit, has_youtube)

    processed = 0
    try:
        for source in group_sources:
            sname = source.get('name', f"source_{source.get('id')}")
            try:
                if not browser_page:
                    browser_playwright, browser_context, browser_page = _launch_browser_safe(visible=is_interactive_mode)
                if not browser_page:
                    logging.error(f"[BrowserGroup:{group_name}] Browser unavailable, skipping source '{sname}'")
                    continue

                count = _fetch_and_process_source(
                    source, rss_fetcher, sources, source_map,
                    user_db, ai_engine, vector_store, fetch_stats,
                    min_upvotes, min_comments, cutoff_date, fetching_config,
                    browser_page, browser_context,
                    reddit_fetched_counter, youtube_fetched_counter,
                    twitter_fetched_counter, counter_lock,
                    is_interactive=is_interactive_mode,
                    discussion_cutoff_date=discussion_cutoff_date,
                    discussion_update_cutoff=discussion_update_cutoff,
                    discussion_too_new_cutoff=discussion_too_new_cutoff
                )
                processed += count
            except LoginRequiredError:
                logging.warning(f"[BrowserGroup:{group_name}] Login required during source '{sname}', relaunching visible...")
                if browser_playwright:
                    _close_browser(browser_playwright, browser_context)
                browser_playwright, browser_context, browser_page = _launch_browser_safe(visible=True)
                is_interactive_mode = True
                if browser_page:
                    try:
                        count = _fetch_and_process_source(
                            source, rss_fetcher, sources, source_map,
                            user_db, ai_engine, vector_store, fetch_stats,
                            min_upvotes, min_comments, cutoff_date, fetching_config,
                            browser_page, browser_context,
                            reddit_fetched_counter, youtube_fetched_counter,
                            twitter_fetched_counter, counter_lock,
                            is_interactive=True,
                            discussion_cutoff_date=discussion_cutoff_date,
                            discussion_update_cutoff=discussion_update_cutoff,
                            discussion_too_new_cutoff=discussion_too_new_cutoff
                        )
                        processed += count
                    except Exception as retry_exc:
                        logging.error(f"[BrowserGroup:{group_name}] Retry failed for source '{sname}': {retry_exc}")
                else:
                    logging.error(f"[BrowserGroup:{group_name}] Failed to relaunch browser in visible mode.")
            except Exception as exc:
                logging.error(f"[BrowserGroup:{group_name}] Source '{sname}' processing failed: {exc}", exc_info=True)
    finally:
        if browser_playwright:
            _close_browser(browser_playwright, browser_context)

    logging.info(f"[BrowserGroup:{group_name}] Finished: {processed} articles processed")
    return processed

def fetch_articles_for_sources(sources: list, user_db: UserDatabase, ai_engine: AIEngine,
                               vector_store: VectorStore, fetch_stats: 'FetchStats' = None,
                               _split_first_party: bool = True) -> int:
    """
    Fetch and process articles for the given RSS sources.
    Grouping is by source URL, no longer pulling the whole RSS list up front:
      - reddit.com → the reddit browser group
      - youtube.com / youtu.be → the youtube browser group
      - URLs matching fetching.playwright_domains → the other browser group
      - everything else → the non-browser thread pool
    Each browser group gets its own thread + profile, parsing its feed only when a source's turn comes (or scraping the
    search page directly for a reddit keyword source), then processing entries serially, which avoids a list-phase burst.
    """
    if not sources:
        return 0

    # Process company/lab/government sources before media and discussion feeds.
    # LSH and vector deduplication keep the first matching account of an event,
    # so this ordering makes an official announcement the canonical story while
    # still allowing independent reporting when it adds genuinely new material.
    if _split_first_party:
        first_party = [source for source in sources if _is_first_party_source(source)]
        secondary = [source for source in sources if not _is_first_party_source(source)]
        if first_party and secondary:
            logging.info(
                "First-party source phase: %d official sources before %d secondary sources",
                len(first_party), len(secondary)
            )
            official_count = fetch_articles_for_sources(
                first_party, user_db, ai_engine, vector_store,
                fetch_stats=fetch_stats, _split_first_party=False
            )
            secondary_count = fetch_articles_for_sources(
                secondary, user_db, ai_engine, vector_store,
                fetch_stats=fetch_stats, _split_first_party=False
            )
            return official_count + secondary_count

    feeds_config = [{'url': s['url'], 'name': s['name'], 'id': s['id'], 'description': s.get('description', s['name'])} for s in sources]
    rss_fetcher = get_news_collector(feeds_config)

    if fetch_stats is None:
        fetch_stats = FetchStats()

    source_map = {s['id']: s for s in sources}

    config = ConfigLoader.get_instance()
    fetching_config = config.get('fetching', {})
    discussion_config = fetching_config.get('discussion', {})
    min_upvotes = discussion_config.get('min_likes', 0)
    min_comments = discussion_config.get('min_replies', 0)

    all_first_party = all(_is_first_party_source(source) for source in sources)
    age_key = 'official_article_max_age_days' if all_first_party else 'article_max_age_days'
    article_max_age_days = fetching_config.get(
        age_key, fetching_config.get('article_max_age_days', 7)
    )
    cutoff_date = datetime.now(timezone.utc) - timedelta(days=article_max_age_days)
    discussion_cutoff_date = datetime.now(timezone.utc) - timedelta(days=discussion_config.get('max_age_days', 3))
    discussion_update_cutoff = datetime.now(timezone.utc) - timedelta(hours=discussion_config.get('max_update_hours', 24))
    discussion_too_new_cutoff = datetime.now(timezone.utc) - timedelta(hours=discussion_config.get('min_age_hours', 6))

    playwright_domains = [d.lower() for d in fetching_config.get('playwright_domains', [])]

    # ===== Group by source URL =====
    reddit_sources = []
    youtube_sources = []
    other_browser_sources = []
    non_browser_sources = []
    for s in sources:
        url_lower = (s.get('url') or '').lower()
        if getattr(rss_fetcher, 'backend', None) == 'agent_reach':
            non_browser_sources.append(s)
        elif 'reddit.com' in url_lower:
            reddit_sources.append(s)
        elif 'youtube.com' in url_lower or 'youtu.be' in url_lower:
            youtube_sources.append(s)
        elif playwright_domains and any(d in url_lower for d in playwright_domains):
            other_browser_sources.append(s)
        else:
            non_browser_sources.append(s)

    def _sort_lru(srcs):
        return sorted(
            srcs,
            key=lambda s: (s.get('last_fetch_at') is not None, s.get('last_fetch_at', ''))
        )
    reddit_sources = _sort_lru(reddit_sources)
    youtube_sources = _sort_lru(youtube_sources)
    other_browser_sources = _sort_lru(other_browser_sources)
    non_browser_sources = _sort_lru(non_browser_sources)

    logging.info(
        f"Source classification: reddit={len(reddit_sources)}, "
        f"youtube={len(youtube_sources)}, other_browser={len(other_browser_sources)}, "
        f"non_browser={len(non_browser_sources)}"
    )

    import threading
    counter_lock = threading.Lock()
    reddit_fetched_counter = [0]
    youtube_fetched_counter = [0]
    twitter_fetched_counter = [0]

    processed_count = 0

    # ===== Non-browser sources: thread pool in parallel (each worker parses its own feed, then processes entries serially) =====
    if non_browser_sources:
        concurrency = fetching_config.get('concurrency', 5)
        max_workers = max(1, min(concurrency, len(non_browser_sources)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_source = {
                executor.submit(
                    _fetch_and_process_source,
                    s, rss_fetcher, sources, source_map,
                    user_db, ai_engine, vector_store, fetch_stats,
                    min_upvotes, min_comments, cutoff_date, fetching_config,
                    None, None,
                    reddit_fetched_counter, youtube_fetched_counter, twitter_fetched_counter,
                    counter_lock, False,
                    discussion_cutoff_date, discussion_update_cutoff, discussion_too_new_cutoff
                ): s for s in non_browser_sources
            }
            for future in concurrent.futures.as_completed(future_to_source):
                s = future_to_source[future]
                try:
                    processed_count += future.result()
                except Exception as exc:
                    logging.error(f"Source '{s.get('name')}' processing failed: {exc}", exc_info=True)

    # ===== Browser groups: 3 groups in parallel, serial within a group (list fetch + content fetch included) =====
    groups = []
    if reddit_sources:
        groups.append(('reddit', reddit_sources))
    if youtube_sources:
        groups.append(('youtube', youtube_sources))
    if other_browser_sources:
        groups.append(('other', other_browser_sources))

    if groups:
        logging.info(f"Parallel browser groups: {[(n, len(g)) for n, g in groups]}")
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(groups)) as executor:
            future_to_group = {
                executor.submit(
                    _process_browser_group,
                    name, group_sources, rss_fetcher, sources, source_map,
                    user_db, ai_engine, vector_store, fetch_stats,
                    min_upvotes, min_comments, cutoff_date, fetching_config,
                    reddit_fetched_counter, youtube_fetched_counter,
                    twitter_fetched_counter, counter_lock,
                    discussion_cutoff_date=discussion_cutoff_date,
                    discussion_update_cutoff=discussion_update_cutoff,
                    discussion_too_new_cutoff=discussion_too_new_cutoff
                ): name for name, group_sources in groups
            }
            for future in concurrent.futures.as_completed(future_to_group):
                name = future_to_group[future]
                try:
                    processed_count += future.result()
                except Exception as exc:
                    logging.error(f"Browser group '{name}' failed: {exc}", exc_info=True)

    rss_fetcher.close()
    return processed_count

def run_pipeline():
    """Main pipeline: fetch articles for all active RSS sources."""
    logging.info("Starting Polyemergence collection pipeline...")
    config = ConfigLoader.get_instance()
    collector = get_news_collector([])
    if getattr(collector, 'backend', None) == 'agent_reach' and os.environ.get('GITHUB_ACTIONS') != 'true':
        raise RuntimeError('News collection is cloud-only; dispatch GitHub Actions instead')
    logging.info('Collection backend: %s', getattr(collector, 'backend', 'legacy'))
    
    # 1. Init modules
    user_db = UserDatabase()
    llm_config = config.get('llm')
    
    ai_engine = AIEngine(llm_config)
    vector_store = VectorStore()
    
    # One shared statistics instance, so every collection pipeline reports into a single report
    fetch_stats = FetchStats()
    
    # 2. Get all RSS sources (no longer filtered by user association)
    all_sources = user_db.get_all_rss_sources()
    # Keep retired feed records and their article history intact while avoiding
    # repeated requests to sources disabled in the active deployment profile.
    excluded_urls = set(config.get('fetching', {}).get('excluded_source_urls', []))
    all_sources = [source for source in all_sources if source.get('url') not in excluded_urls]
    
    rss_sources = []
    twitter_sources = []
    for s in all_sources:
        if is_github_trending_source(s):
            # The dedicated collector owns this popularity list and its run
            # marker. Treating its HTML as RSS races last_fetch_at updates.
            continue
        url = s.get('url', '')
        desc_original = s.get('description', '').strip()
        desc = desc_original.lower()
        # Reddit keyword search sources: the original URL is kept, recognized inside the RSS pipeline, which then scrapes the search page directly
        if 'reddit.com' in url and desc.startswith('keyword '):
            rss_sources.append(s)
            continue
        if desc.startswith('keyword ') or desc.startswith('kol '):
            twitter_sources.append(s)
        else:
            rss_sources.append(s)
    
    # 3. Run first-party RSS/newsroom sources before every secondary pipeline.
    # This guarantees that semantic deduplication keeps the vendor's own
    # announcement instead of whichever media, social, or GitHub job wins a
    # concurrency race.
    first_party_rss = [source for source in rss_sources if _is_first_party_source(source)]
    secondary_rss = [source for source in rss_sources if not _is_first_party_source(source)]
    if first_party_rss:
        logging.info(
            "Running %d first-party sources before secondary pipelines",
            len(first_party_rss)
        )
        processed = fetch_articles_for_sources(
            first_party_rss, user_db, ai_engine, vector_store,
            fetch_stats=fetch_stats, _split_first_party=False
        )
        logging.info("First-party RSS Pipeline Finished. Processed: %d", processed)

    # 4-6. Secondary RSS / Twitter / GitHub pipelines run in parallel.
    # They remain independent: UserDatabase uses a thread-safe connection pool,
    # fetch_stats has its own lock, and each browser pipeline uses a separate
    # Playwright profile.
    pipeline_jobs = []
    if not secondary_rss:
        logging.info("No secondary RSS sources found. Skipping secondary RSS fetch.")
    else:
        logging.info(f"Found {len(secondary_rss)} secondary RSS sources")
        pipeline_jobs.append(('RSS', lambda: fetch_articles_for_sources(
            secondary_rss, user_db, ai_engine, vector_store,
            fetch_stats=fetch_stats, _split_first_party=False)))

    if getattr(collector, 'backend', None) != 'agent_reach':
        pipeline_jobs.append(('Twitter', lambda: fetch_twitter_posts(
            twitter_sources, user_db, ai_engine, vector_store, fetch_stats=fetch_stats)))
    elif twitter_sources:
        logging.info('Skipping %d authenticated social sources; no account/cookie configured', len(twitter_sources))
    pipeline_jobs.append(('GitHub', lambda: fetch_github_trending(
        user_db, ai_engine, vector_store, fetch_stats=fetch_stats,
        collector=collector if getattr(collector, 'backend', None) == 'agent_reach' else None)))

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(pipeline_jobs)) as executor:
        future_to_name = {executor.submit(job): name for name, job in pipeline_jobs}
        for future in concurrent.futures.as_completed(future_to_name):
            name = future_to_name[future]
            try:
                processed = future.result()
                logging.info(f"{name} Pipeline Finished. Processed: {processed}")
            except Exception as e:
                logging.error(f"{name} pipeline failed: {e}", exc_info=True)

    # 7. Print one statistics report across every collection pipeline
    fetch_stats.log_report()
    collector.close()
    
    logging.info("All pipelines finished.")

