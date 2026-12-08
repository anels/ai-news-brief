import os
from openai import OpenAI
import json
import logging
import threading
import time
from editorial_domains import category_ids, taxonomy_prompt
from content_language import validate_localized_fields

TOPIC_CATEGORIES = set(category_ids())


def normalize_topic_category(value, source_category=None):
    category = str(value or '').strip().lower().replace('-', '_').replace(' ', '_')
    if category in TOPIC_CATEGORIES:
        return category
    if source_category == 'opensource':
        return 'open_source'
    return 'company'

class AIEngine:
    
    def __init__(self, config):
        self.client = OpenAI(
            api_key=os.environ.get("DEEPSEEK_API_KEY") or config['api_key'],
            base_url=config['base_url']
        )
        self.model = config['model_name']
        # Load AI timeout from fetching config
        from config_loader import ConfigLoader
        fetching_config = ConfigLoader.get_instance().get('fetching', {})
        self.ai_timeout = fetching_config.get('ai_timeout', 90)
        self.max_input_chars = fetching_config.get('max_input_chars', 8000)
        self.min_request_interval = fetching_config.get('llm_min_interval_seconds', 0)
        self._request_lock = threading.Lock()
        self._last_request_at = 0.0
        # The prompts directory path
        self.prompts_dir = os.path.join(os.path.dirname(__file__), 'prompts')
        # Preload the generic prompts
        self._prompt_cache = {}

    def _create_chat_completion(self, **kwargs):
        """Serialize LLM calls and respect free-tier request-rate limits."""
        with self._request_lock:
            elapsed = time.monotonic() - self._last_request_at
            delay = max(0, self.min_request_interval - elapsed)
            if delay:
                logging.info(f"LLM rate limit guard: waiting {delay:.1f}s")
                time.sleep(delay)
            try:
                return self.client.chat.completions.create(**kwargs)
            finally:
                self._last_request_at = time.monotonic()

    def _get_prompt_for_category(self, category: str) -> str:
        """
        Reads the prompt file for the article's category.
        
        Args:
            category: the article category name
            
        Returns:
            The prompt text as a string
        """
        # Public taxonomy is broader than the small set of editorial prompt
        # templates. Route every supported category to an intentional template
        # instead of silently producing an empty system prompt.
        prompt_aliases = {
            'models': 'news',
            'company': 'news',
            'startups': 'news',
            'research': 'news',
            'biotech': 'news',
            'policy': 'news',
            'business': 'news',
            'society': 'news',
            'open_source': 'opensource',
        }
        category = prompt_aliases.get((category or 'news').lower(), (category or 'news').lower())
            
        # Fetch the matching prompt file name
        prompt_file = category.lower() + '.txt'
        prompt_path = os.path.join(self.prompts_dir, prompt_file)
        
        try:
            with open(prompt_path, 'r', encoding='utf-8') as f:
                return f.read()
        except FileNotFoundError:
            logging.warning(f"Prompt file not found: {prompt_path}, using news")
            # Unknown future taxonomy values safely inherit the general news
            # contract, which contains the required bilingual JSON schema.
            default_path = os.path.join(self.prompts_dir, 'news.txt')
            try:
                with open(default_path, 'r', encoding='utf-8') as f:
                    return f.read()
            except FileNotFoundError:
                logging.error("News prompt file not found")
                return ""

    def _load_prompt(self, filename: str) -> str:
        """Loads the named prompt file."""
        if filename in self._prompt_cache:
            return self._prompt_cache[filename]
        
        prompt_path = os.path.join(self.prompts_dir, filename)
        try:
            with open(prompt_path, 'r', encoding='utf-8') as f:
                content = f.read()
                self._prompt_cache[filename] = content
                return content
        except FileNotFoundError:
            logging.error(f"Prompt file not found: {prompt_path}")
            return ""

    def summarize_content(self, text, title=None, category=None, timeout=None):
        """
        Summarizes the article content with bilingual (English + Chinese) summaries and titles.
        
        Args:
            text: the article body
            title: the original title (optional)
            category: the article category (optional), used to pick the matching prompt
            timeout: the timeout
            
        Returns a tuple: (summary_en, summary_zh, long_summary_en, long_summary_zh, importance_score, tags, title_en, title_zh)
        """
        title_section = f'Original Title: "{title}"\n\n' if title else ''
        
        # Pick the prompt for the category, as the system message
        system_prompt = self._get_prompt_for_category(category) + """

# Polyemergence Method scoring (required)
Score the item with five separate integer fields from 0 to 100:
- signal_score: how novel, timely, verified, and meaningfully different the event is.
- structure_score: whether it changes competitive dynamics, connects multiple actors or domains, or reveals a durable industry pattern.
- consequence_score: the breadth and depth of likely effects on companies, investors, workers, policymakers, users, or society.
- confidence_score: evidence quality, source directness, factual specificity, and corroboration visible in the supplied text.
- momentum_score: observable attention and rate of adoption or discussion. Popularity belongs here, not in importance.

Set importance_score to round(signal_score * 0.35 + structure_score * 0.35 + consequence_score * 0.30).
Company fame, source prestige, follower counts, likes, comments, stars, and trending rank MUST NOT directly raise signal_score, structure_score, consequence_score, or importance_score. They may affect confidence_score or momentum_score only. Preserve the editorial relevance rule: at least one registered Polyemergence domain must be a core subject; unrelated content must receive importance_score 0.
Include all five component fields plus importance_score in the JSON output.

# Evidence boundaries and attribution (required for both languages)
- Attribute first-party announcements and performance claims to the company, institution, agency or authors (for example, "IBM reports..." / "据 IBM 称..."). Do not rewrite their claims as independently established facts.
- A university newsroom is not a peer-reviewed paper. A preprint is not proof of peer review, and first-party publication is not independent validation. State the actual document type and limitations visible in the supplied text.
- Clearly separate reported facts from interpretation. Describe potential effects conditionally and identify what is not yet tested; never invent corroboration, outcomes, adoption, commercial deployment, or longitudinal evidence.
- Do not add marketing superlatives such as "the strongest", "game-changing", "彻底颠覆", "最强", "硬刚", or "全面碾压". If a source uses them, replace them with the specific measured claim and its attribution, baseline and conditions when supplied.
- The structure and consequence scores are an editorial assessment based on this one supplied document, not proof of a historical trend or evidence that a predicted impact has happened. Source prestige alone cannot establish accuracy or replication.

# Output language boundaries (required)
- Every title_en, summary_en and long_summary_en field must use English prose.
- Every title_zh, summary_zh and long_summary_zh field must use Chinese prose. Keep technical names, code and numbers as appropriate, but never copy English paragraphs into Chinese fields or Chinese paragraphs into English fields.
""" + taxonomy_prompt()
        
        # The article body goes as the user message, with a format reminder appended at the end to exploit the attention at the tail
        user_content = f"""{title_section}Text:
{text[:self.max_input_chars]}

---
Reminder: You MUST output valid JSON in the exact format specified in your instructions. 严格遵守所有约束条件。"""

        # The LLM occasionally omits a field, leaving the front end an empty summary. Validate summary completeness and retry once when missing:
        # both bilingual short summaries are required; the long summary is required only when the source is long enough (>=1000 chars, matching the prompt threshold),
        # and a too-short source may omit it. china_blocked or score=0 articles are dropped downstream anyway, so no retry is needed.
        long_required = len(text or '') >= 1000
        last_data = None
        for attempt in range(2):
            try:
                response = self._create_chat_completion(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content}
                    ],
                    temperature=0.3,
                    response_format={"type": "json_object"},
                    timeout=timeout if timeout else self.ai_timeout
                )
                data = json.loads(response.choices[0].message.content.strip())
                if not isinstance(data, dict):
                    raise ValueError("Summary output must be a JSON object")
            except Exception as e:
                logging.error(f"AI Summarization failed (attempt {attempt + 1}/2): {e}")
                continue

            last_data = data
            will_be_dropped = data.get('china_blocked', False) or data.get('importance_score', 0) == 0
            short_ok = bool(data.get('summary_en', '').strip()) and bool(data.get('summary_zh', '').strip())
            long_ok = (not long_required) or (
                bool(data.get('long_summary_en', '').strip()) and bool(data.get('long_summary_zh', '').strip())
            )
            wrong_language_fields = validate_localized_fields(data)
            if will_be_dropped or (short_ok and long_ok and not wrong_language_fields):
                break
            if attempt == 0:
                reason = (
                    f"short_ok={short_ok}, long_ok={long_ok}, long_required={long_required}, "
                    f"wrong_language_fields={wrong_language_fields}"
                )
                logging.warning(f"Invalid summary ({reason}), retrying... title={title[:40] if title else ''}")
                user_content += (
                    "\n\nOutput validation failed: " + reason + ". "
                    "Regenerate the complete JSON with both required summaries. "
                    "Use English prose for all _en fields and Chinese prose for all _zh fields."
                )

        # All collection paths consume this tuple. Fail closed after the same
        # two attempts so none can persist a swapped-language summary, even if
        # an optional long summary or an otherwise dropped item was affected.
        if last_data is not None:
            wrong_language_fields = validate_localized_fields(last_data)
            if wrong_language_fields:
                logging.error(f"Rejecting wrong-language summary fields: {wrong_language_fields}")
                last_data = None

        if last_data is None:
            return '', '', '', '', 0, [], '', '', normalize_topic_category(None, category), False, {
                'signal': 0, 'structure': 0, 'consequence': 0, 'confidence': 0, 'momentum': 0
            }

        def bounded_score(name, fallback=0):
            try:
                return max(0, min(100, int(round(float(last_data.get(name, fallback))))))
            except (TypeError, ValueError):
                return max(0, min(100, int(round(float(fallback or 0)))))

        legacy_importance = bounded_score('importance_score')
        signal = bounded_score('signal_score', legacy_importance)
        structure = bounded_score('structure_score', legacy_importance)
        consequence = bounded_score('consequence_score', legacy_importance)
        method_importance = round(signal * 0.35 + structure * 0.35 + consequence * 0.30)
        scores = {
            'signal': signal,
            'structure': structure,
            'consequence': consequence,
            'confidence': bounded_score('confidence_score', 50),
            'momentum': bounded_score('momentum_score', 50),
        }

        tags = last_data.get('tags', [])
        if len(tags) > 5:
            tags = tags[:5]
        return (
            last_data.get('summary_en', ''),
            last_data.get('summary_zh', ''),
            last_data.get('long_summary_en', ''),
            last_data.get('long_summary_zh', ''),
            0 if legacy_importance == 0 else method_importance,
            tags,
            last_data.get('title_en', ''),
            last_data.get('title_zh', ''),
            normalize_topic_category(last_data.get('category'), category),
            last_data.get('china_blocked', False),
            scores
        )



    def analyze_user_persona(self, interest_description: str) -> dict:
        """
        Analyze user persona based on their interest description.
        Returns dict with 'positive_interest', 'negative_tags', and 'categories'.
        """
        prompt_template = self._load_prompt('analyze_user_persona.txt')
        prompt = prompt_template.format(
            interest_description=interest_description if interest_description else "用户未提供自述"
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                response_format={"type": "json_object"}
            )
            content = response.choices[0].message.content.strip()
            data = json.loads(content)
            
            # Ensure lists are valid
            categories = data.get('categories', [])
            if not isinstance(categories, list):
                categories = []
            
            negative_tags = data.get('negative_tags', [])
            if not isinstance(negative_tags, list):
                negative_tags = []
            
            return {
                'positive_interest': data.get('positive_interest', ''),
                'negative_tags': negative_tags[:5],  # Max 5 negative tags
                'categories': categories[:10],  # Max 10 categories
                # Backward compatibility
                'persona': data.get('positive_interest', '')
            }
        except Exception as e:
            logging.error(f"AI Persona Analysis failed: {e}")
            return None

    def recommend_rss_sources(self, user_persona: str, interest_description: str,
                               existing_sources: list = None) -> list:
        """
        Recommend RSS sources based on user persona and interests.
        
        Args:
            user_persona: AI-generated user persona description
            interest_description: User's self-described interests
            
        Returns:
            List of dicts with 'url', 'name', 'description' for recommended RSS feeds
        """
        
        prompt_template = self._load_prompt('recommend_rss_sources.txt')
        prompt = prompt_template.format(
            user_persona=user_persona if user_persona else "暂无用户画像",
            interest_description=interest_description if interest_description else "用户未提供兴趣描述"
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.4,
                response_format={"type": "json_object"}
            )
            content = response.choices[0].message.content.strip()
            data = json.loads(content)
            
            sources = data.get('rss_sources', [])
            
            # Validate and clean up results
            valid_sources = []
            for src in sources:
                if src.get('url') and src.get('name'):
                    valid_sources.append({
                        'url': src['url'].strip(),
                        'name': src['name'].strip(),
                        'description': src.get('description', '').strip()
                    })
            
            logging.info(f"AI recommended {len(valid_sources)} RSS sources")
            return valid_sources
            
        except Exception as e:
            logging.error(f"AI RSS Recommendation failed: {e}")
            return []

