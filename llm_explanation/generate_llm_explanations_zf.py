print("Script started.")
"""
Script: generate_llm_explanations_zf.py
Description: Generates zero-shot and few-shot age appropriateness explanations for recommended items using LLM. 
Outputs all explanations for one user in a single file (both .txt and .json), with word and character counts, in llm_explanation/ directory. No chain-of-thought explanations.
"""
import os
import json
import requests
import time
from typing import List, Dict

MODIFIED_DATASET = os.path.join(os.path.dirname(__file__), '..', 'datasets', 'modified_dataset', 'KG_version2')
USER_JSON = os.path.join(os.path.dirname(__file__), '..', 'datasets', 'modified_dataset', 'trained_models', 'recommendations', 'selected_user_ids.json')
KG_FINAL = os.path.join(MODIFIED_DATASET, 'kg_final.txt')
LLM_EXPLANATION_DIR = os.path.join(os.path.dirname(__file__), 'llm_explanation')

RELATION_MAPPING = os.path.join(MODIFIED_DATASET, 'relation_list.txt')
ENTITY_MAPPING = os.path.join(MODIFIED_DATASET, 'entity_list.txt')


# Use Groq API (same as generate_llm_explanations.py)
MODEL_NAME =  "llama-3.1-8b-instant"  # or your preferred model
API_TOKEN = ''  # Set your API key here
API_URL = "https://api.groq.com/openai/v1/chat/completions"

SLEEP_TIME = 60  # seconds between API calls to avoid rate limiting
TOP_N = 10      # number of candidate items per user to process

def load_mappings():
    relation_map = {}
    with open(RELATION_MAPPING, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split('\t')
                if len(parts) >= 2:
                    rel_id = parts[0]
                    rel_name = parts[1]
                    relation_map[rel_id] = rel_name
    entity_map = {}
    with open(ENTITY_MAPPING, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split('\t')
                if len(parts) >= 3:
                    entity_id = parts[0]
                    entity_type = parts[1]
                    entity_name = parts[2]
                    entity_map[entity_id] = {
                        'type': entity_type,
                        'name': entity_name
                    }
    return relation_map, entity_map

def load_user_profiles(json_path: str) -> List[Dict]:
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data['user_profiles']

def load_candidate_items(user_id: int) -> List[str]:
    fname = os.path.join(os.path.dirname(__file__), '..', 'datasets', 'modified_dataset', 'trained_models', 'recommendations', f"candidate_recommendations_user{user_id}.txt")
    if not os.path.exists(fname):
        return []
    items = []
    with open(fname, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('#') or not line:
                continue
            if '|' in line:
                movie_id = line.split('|')[0].strip()
                items.append(movie_id)
    return items

def fetch_item_triples(item_id: str, kg_path: str) -> List[str]:
    triples = []
    risky_content_entities = []
    with open(kg_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 3 and parts[0] == item_id:
                triples.append(line)
                if parts[1] == '6':
                    risky_content_entities.append(parts[2])
    with open(kg_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 3 and parts[0] in risky_content_entities:
                triples.append(line)
    return triples

# Convert triple IDs to readable names (copied from main script)
def convert_triple_to_readable(triple: str, entity_map: Dict, relation_map: Dict) -> str:
    parts = triple.split()
    if len(parts) < 3:
        return triple
    subj, rel, obj = parts[0], parts[1], parts[2]
    subj_name = entity_map.get(subj, {}).get('name', subj)
    rel_name = relation_map.get(rel, rel)
    obj_name = entity_map.get(obj, {}).get('name', obj)
    return f'"{subj_name}" {rel_name} "{obj_name}"'

def user_profile_to_rdf(user: Dict) -> List[str]:
    triples = []
    user_id = user['user_id']
    if 'age_group' in user:
        triples.append(f"user_{user_id} age_group {user['age_group']}")
    return triples

def format_prompt(user_rdf: List[str], item_rdf: List[str], prompt_type: str, few_shot_examples: List[str]=None) -> str:
    base = f"User profile RDF triples:\n" + '\n'.join(user_rdf) + "\n\nItem RDF triples:\n" + '\n'.join(item_rdf) + "\n\n"
    if prompt_type == 'zero-shot':
        return base + "Explain if this item is age appropriate for the user. Be concise (max 2-3 sentences)."
    elif prompt_type == 'few-shot':
        examples = '\n\n'.join(few_shot_examples) if few_shot_examples else ''
        return examples + "\n\n" + base + "Explain if this item is age appropriate for the user. Be concise (max 2-3 sentences)."
    else:
        return base

def get_few_shot_examples() -> List[str]:
    return [
        "User profile RDF triples:\nuser_1 age_group Teen\n\nItem RDF triples:\nmovie_123 movie_genre Horror\nmovie_123 has_mpaa_rating R\n\nExplanation: Not age appropriate. R-rated horror film exceeds Teen age group guidelines.",
        "User profile RDF triples:\nuser_2 age_group Adult\n\nItem RDF triples:\nmovie_456 movie_genre Drama\nmovie_456 has_mpaa_rating PG\n\nExplanation: Age appropriate. PG drama is suitable for all adult age groups."
    ]

def run_llm(prompt: str) -> str:
    headers = {
        "Authorization": f"Bearer {API_TOKEN}",
        "Content-Type": "application/json"
    }
    if "few-shot" in prompt.lower():
        max_tokens = 300
    else:
        max_tokens = 200
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0
    }
    response = requests.post(API_URL, headers=headers, json=payload)
    time.sleep(SLEEP_TIME)
    if response.status_code == 200:
        data = response.json()
        result = data["choices"][0]["message"]["content"].strip()
        return result
    else:
        return f"Error: {response.status_code} {response.text}"

def main():
    print("Loading mappings...")
    relation_map, entity_map = load_mappings()
    print("Creating output directory if needed...")
    os.makedirs(LLM_EXPLANATION_DIR, exist_ok=True)
    print(f"Loading user profiles from {USER_JSON} ...")
    user_profiles = load_user_profiles(USER_JSON)
    print(f"Loaded {len(user_profiles)} user profiles.")
    few_shot_examples = get_few_shot_examples()
    for user in user_profiles:
        user_id = user['user_id']
        print(f"Processing user {user_id}...")
        user_profile = user_profile_to_rdf(user)
        candidate_items = load_candidate_items(user_id)
        print(f"  Found {len(candidate_items)} candidate items for user {user_id}.")
        results = []
        for idx, item_id in enumerate(candidate_items[:TOP_N]):
            print(f"    [{idx+1}/{TOP_N}] Processing item {item_id} for user {user_id}...")
            item_triples = fetch_item_triples(item_id, KG_FINAL)
            # Use convert_triple_to_readable for all triples
            readable_triples = [convert_triple_to_readable(triple, entity_map, relation_map) for triple in item_triples]
            movie_name = entity_map.get(item_id, {}).get('name', item_id)
            explanations = {}
            for prompt_type in ['zero-shot', 'few-shot']:
                print(f"      Calling LLM for {prompt_type}...")
                prompt = format_prompt(user_profile, readable_triples, prompt_type, few_shot_examples if prompt_type=='few-shot' else None)
                explanation = run_llm(prompt)
                explanations[prompt_type] = explanation
            metrics = {}
            for prompt_type in explanations:
                text = explanations[prompt_type]
                metrics[prompt_type] = {
                    'words': len(text.split()),
                    'characters': len(text),
                }
            results.append({
                'movie_id': item_id,
                'movie_name': movie_name,
                'zero_shot': explanations['zero-shot'],
                'zero_shot_words': metrics['zero-shot']['words'],
                'zero_shot_chars': metrics['zero-shot']['characters'],
                'few_shot': explanations['few-shot'],
                'few_shot_words': metrics['few-shot']['words'],
                'few_shot_chars': metrics['few-shot']['characters'],
            })
        # TXT output
        txt_path = os.path.join(LLM_EXPLANATION_DIR, f"explanation_user{user_id}_zf.txt")
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(f"User Profile: {user}\n\n")
            f.write(f"{'Movie ID':<10} | {'Movie Name':<40} | {'ZS Words':<8} | {'ZS Chars':<8} | {'FS Words':<8} | {'FS Chars':<8}\n")
            f.write(f"{'-'*120}\n")
            for r in results:
                f.write(f"{r['movie_id']:<10} | {r['movie_name']:<40} | {r['zero_shot_words']:<8} | {r['zero_shot_chars']:<8} | {r['few_shot_words']:<8} | {r['few_shot_chars']:<8}\n")
            f.write(f"\n{'='*120}\n\n")
            for r in results:
                f.write(f"[MOVIE: {r['movie_id']} - {r['movie_name']}]\n")
                f.write(f"[ZERO-SHOT] ({r['zero_shot_words']} words, {r['zero_shot_chars']} chars)\n{r['zero_shot']}\n\n")
                f.write(f"[FEW-SHOT] ({r['few_shot_words']} words, {r['few_shot_chars']} chars)\n{r['few_shot']}\n\n")
                f.write(f"{'-'*80}\n")
        print(f"Saved explanations for user {user_id} to {txt_path}")
        # JSON output
        json_path = os.path.join(LLM_EXPLANATION_DIR, f"explanation_user{user_id}_zf.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump({
                'user_profile': user,
                'results': results
            }, f, indent=2)
        print(f"Saved JSON for user {user_id} to {json_path}")

if __name__ == "__main__":
    main()
