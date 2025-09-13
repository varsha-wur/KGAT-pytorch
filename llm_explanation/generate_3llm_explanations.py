"""
Script: generate_llm_explanations.py
Description: Generates age appropriateness explanations for recommended items using Llama-3-70B-Instruct.
Reads user profiles from selected_user_ids.json and candidate recommendations from candidate_recommendations_userX.txt files.
Fetches item info from kg_final.txt, converts all data to RDF triples, and generates explanations (zero-shot, few-shot, chain-of-thought).
Outputs are saved in llm_explanation/ as .txt and .json, and printed in tabular format to the console.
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

# Mapping files for KG_version2
RELATION_MAPPING = os.path.join(MODIFIED_DATASET, 'relation_list.txt')
ENTITY_MAPPING = os.path.join(MODIFIED_DATASET, 'entity_list.txt')

#MODEL_NAME =  "llama-3.1-8b-instant" #"llama-3.3-70b-versatile"
#API_TOKEN = ''  # Set your API key here
#API_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL_NAME = "meta-llama/llama-3.3-70b-instruct:free"
OPEN_ROUTER_TOKEN = ""
OPEN_ROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"

sleep_time = 5

# Utility functions
def load_mappings():
    """Load all mapping dictionaries for KG_version2"""
    
    # Load relation mappings
    relation_map = {}
    with open(RELATION_MAPPING, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split('\t')
                if len(parts) >= 2:
                    rel_id = parts[0]
                    rel_name = parts[1]
                    relation_map[rel_id] = rel_name  # relation_id -> relation_name
    
    # Load entity mappings  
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
                    }  # entity_id -> {type, name}
    
    return relation_map, entity_map

def convert_triple_to_readable(triple: str, relation_map: Dict, entity_map: Dict) -> str:
    """Convert a triple from IDs to readable names"""
    parts = triple.split()
    if len(parts) < 3:
        return triple
    
    subject_id, relation_id, object_id = parts[0], parts[1], parts[2]
    
    # Get readable names
    subject_name = entity_map.get(subject_id, {}).get('name', f"entity_{subject_id}")
    relation_name = relation_map.get(relation_id, f"relation_{relation_id}")
    object_name = entity_map.get(object_id, {}).get('name', f"entity_{object_id}")
    
    return f'"{subject_name}" {relation_name} "{object_name}"'

def load_user_profiles(json_path: str) -> List[Dict]:
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data['user_profiles']

def load_candidate_items(user_id: int) -> List[str]:
    fname = os.path.join(os.path.dirname(__file__), '..', 'datasets', 'modified_dataset', 'trained_models', 'recommendations', f"candidate_recommendations_user{user_id}.txt")
    print(f"Looking for candidate file: {fname}")
    if not os.path.exists(fname):
        print(f"File not found: {fname}")
        return []
    
    items = []
    with open(fname, 'r') as f:
        for line in f:
            line = line.strip()
            # Skip comment lines and empty lines
            if line.startswith('#') or not line:
                continue
            # Extract movie ID (first part before |)
            if '|' in line:
                movie_id = line.split('|')[0].strip()
                items.append(movie_id)
    
    print(f"Found {len(items)} candidate items for user {user_id}")
    if items:
        print(f"Sample items: {items[:5]}")
    return items

def fetch_item_triples(item_id: str, kg_path: str) -> List[str]:
    """Extract all triples related to a movie (simplified for KG_version2)"""
    triples = []
    print(f"Searching for item {item_id} in KG file: {kg_path}")
    
    # Get all direct relations from movie
    risky_content_entities = []
    
    with open(kg_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 3 and parts[0] == item_id:
                triples.append(line)
                # Collect risky_content entities for further traversal
                if parts[1] == '6':  # has_risky_content relation
                    risky_content_entities.append(parts[2])
    
    # Follow risky_content entities to get content types and severity levels
    with open(kg_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 3 and parts[0] in risky_content_entities:
                triples.append(line)
    
    print(f"Found {len(triples)} total triples for item {item_id}")
    if len(triples) > 0:
        print(f"Sample triples: {triples[:3]}")
    return triples

def user_profile_to_rdf(user: Dict) -> List[str]:
    """Convert user profile to RDF triples, only including age_group to avoid confusion"""
    triples = []
    user_id = user['user_id']
    
    # Only include age_group to avoid confusion with the misleading 'age' field
    if 'age_group' in user:
        triples.append(f"user_{user_id} age_group {user['age_group']}")
    
    return triples

def format_prompt(user_rdf: List[str], item_rdf: List[str], prompt_type: str, few_shot_examples: List[str]=None) -> str:
    base = f"User profile RDF triples:\n" + '\n'.join(user_rdf) + "\n\nItem RDF triples:\n" + '\n'.join(item_rdf) + "\n\n"
    if prompt_type == 'zero-shot':
        return base + "Explain if this item is age appropriate for the user. Be concise (2-3 sentences max)."
    elif prompt_type == 'few-shot':
        examples = '\n\n'.join(few_shot_examples) if few_shot_examples else ''
        return examples + "\n\n" + base + "Explain if this item is age appropriate for the user. Be concise (2-3 sentences max)."
    elif prompt_type == 'chain-of-thought':
        return base + """Analyze step-by-step in 1-2 sentences if this item is age appropriate for the user and show the reasoning. 
        Be thorough and complete your analysis. Do not stop until the reasoning is fully described. 
        Provide a final conclusion in 1-2 sentences in the end, after your step-by-step analysis"""
    else:
        return base

def get_few_shot_examples() -> List[str]:
    # Concise few-shot examples
    return [
        "User profile RDF triples:\nuser_1 age_group Teen\n\nItem RDF triples:\nmovie_123 movie_genre Horror\nmovie_123 has_mpaa_rating R\n\nExplanation: Not age appropriate. R-rated horror film exceeds Teen age group guidelines.",
        "User profile RDF triples:\nuser_2 age_group Adult\n\nItem RDF triples:\nmovie_456 movie_genre Drama\nmovie_456 has_mpaa_rating PG\n\nExplanation: Age appropriate. PG drama is suitable for all adult age groups."
    ]

def run_llm(prompt: str) -> str:
    print(f"Sending prompt to API...")
    print(f"Prompt preview: {prompt[:200]}...")
    headers = {
        "Authorization": f"Bearer {OPEN_ROUTER_TOKEN}",
        "Content-Type": "application/json"
    }
    
    # Different token limits based on prompt type
    if "step by step" in prompt.lower() or "chain-of-thought" in prompt.lower():
        max_tokens = 5000  # High token limit for complete structured analysis
    elif "few-shot" in prompt.lower():
        max_tokens = 300  # Medium tokens for few-shot
    else:
        max_tokens = 200  # Fewer tokens for zero-shot
    
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0
    }
    #response = requests.post(GROQ_API_URL, headers=headers, json=payload)
    response = requests.post(OPEN_ROUTER_API_URL, headers=headers, data=json.dumps(payload))
    # Add delay to avoid rate limiting
    time.sleep(sleep_time)  #  second delay between API calls

    if response.status_code == 200:
        data = response.json()
        result = data["choices"][0]["message"]["content"].strip()
        print(f"API Response: {result[:100]}...")
        return result
    else:
        error_msg = f"Error: {response.status_code} {response.text}"
        print(error_msg)
        return error_msg

def save_outputs(user_id: int, item_id: str, explanations: Dict[str, str]):
    # Calculate explanation metrics
    metrics = {}
    for prompt_type, explanation in explanations.items():
        if not explanation.startswith("Error:"):
            word_count = len(explanation.split())
            char_count = len(explanation)
            sentence_count = explanation.count('.') + explanation.count('!') + explanation.count('?')
            metrics[prompt_type] = {
                'words': word_count,
                'characters': char_count,
                'sentences': sentence_count
            }
        else:
            metrics[prompt_type] = {
                'words': 0,
                'characters': 0,
                'sentences': 0
            }
    
    # Save as txt with metrics
    txt_path = os.path.join(LLM_EXPLANATION_DIR, f"explanation_user{user_id}_item{item_id}.txt")
    with open(txt_path, 'w') as f:
        f.write(f"EXPLANATION METRICS:\n")
        f.write(f"{'='*50}\n")
        for prompt_type, metric in metrics.items():
            f.write(f"{prompt_type.upper()}: {metric['words']} words, {metric['characters']} chars, {metric['sentences']} sentences\n")
        f.write(f"\n{'='*50}\n\n")
        
        for k, v in explanations.items():
            f.write(f"[{k.upper()}]\n{v}\n\n")
    
    # Save as json with metrics
    json_path = os.path.join(LLM_EXPLANATION_DIR, f"explanation_user{user_id}_item{item_id}.json")
    output_data = {
        'explanations': explanations,
        'metrics': metrics
    }
    with open(json_path, 'w') as f:
        json.dump(output_data, f, indent=2)

def print_table(rows: List[Dict]):
    # Print tabular output to console with metrics
    headers = ["User", "Item", "Zero-Shot (words)", "Few-Shot (words)", "Chain-of-Thought (words)"]
    print("\t".join(headers))
    for row in rows:
        # Calculate word counts for each explanation
        zero_words = len(row['zero-shot'].split()) if not row['zero-shot'].startswith('Error:') else 0
        few_words = len(row['few-shot'].split()) if not row['few-shot'].startswith('Error:') else 0
        cot_words = len(row['chain-of-thought'].split()) if not row['chain-of-thought'].startswith('Error:') else 0
        
        print(f"{row['user']}\t{row['item']}\t{row['zero-shot'][:30]}... ({zero_words})\t{row['few-shot'][:30]}... ({few_words})\t{row['chain-of-thought'][:30]}... ({cot_words})")

def main():
    print(f"Using Groq API for {MODEL_NAME} inference...")
    print(f"Looking for user profiles at: {USER_JSON}")
    print(f"Looking for KG file at: {KG_FINAL}")
    print(f"Output directory: {LLM_EXPLANATION_DIR}")
    
    # Load mappings
    print("Loading entity and relation mappings...")
    relation_map, entity_map = load_mappings()
    print(f"Loaded {len(relation_map)} relations, {len(entity_map)} entities")
    
    # Create output directory if it doesn't exist
    os.makedirs(LLM_EXPLANATION_DIR, exist_ok=True)
    
    user_profiles = load_user_profiles(USER_JSON)
    print(f"Loaded {len(user_profiles)} user profiles")
    
    few_shot_examples = get_few_shot_examples()
    table_rows = []

    for user in user_profiles:
        user_id = user['user_id']
        print(f"\n--- Processing User {user_id} ---")
        user_rdf = user_profile_to_rdf(user)
        print(f"User RDF: {user_rdf}")
        
        candidate_items = load_candidate_items(user_id)
        if not candidate_items:
            print(f"No candidate items found for user {user_id}, skipping...")
            continue
            
        for item_id in candidate_items[:10]:  # Limit to top 10 items
            print(f"\n--- Processing Item {item_id} for User {user_id} ---")
            item_triples = fetch_item_triples(item_id, KG_FINAL)
            if not item_triples:
                print(f"No triples found for item {item_id}, skipping...")
                continue
            
            # Convert triples to readable format
            readable_triples = []
            for triple in item_triples:
                readable_triple = convert_triple_to_readable(triple, relation_map, entity_map)
                readable_triples.append(readable_triple)
            
            print(f"Sample readable triples: {readable_triples[:3]}")
            print(f"\n=== ALL READABLE TRIPLES FOR ITEM {item_id} ===")
            for i, readable_triple in enumerate(readable_triples):
                print(f"  {i+1:2d}. {readable_triple}")
            print("=" * 50)
                
            explanations = {}
            for prompt_type in ['zero-shot', 'few-shot', 'chain-of-thought']:
                print(f"\nGenerating {prompt_type} explanation...")
                prompt = format_prompt(user_rdf, readable_triples, prompt_type, few_shot_examples if prompt_type=='few-shot' else None)
                explanation = run_llm(prompt)
                explanations[prompt_type] = explanation
                
            save_outputs(user_id, item_id, explanations)
            print(f"Saved explanations for user {user_id}, item {item_id}")
            
            # Add delay between movies to manage rate limits
            time.sleep(2)
            
            table_rows.append({
                'user': user_id,
                'item': item_id,
                'zero-shot': explanations['zero-shot'],
                'few-shot': explanations['few-shot'],
                'chain-of-thought': explanations['chain-of-thought']
            })
    
    print(f"\n--- Final Results ---")
    print(f"Generated explanations for {len(table_rows)} user-item pairs")
    if table_rows:
        print_table(table_rows)
    else:
        print("No explanations were generated. Check the debug output above.")

def test_readable_mapping():
    """Test the readable mapping conversion"""
    print("Testing readable mapping conversion...")
    
    # Load mappings
    relation_map, entity_map = load_mappings()
    print(f"Loaded {len(relation_map)} relations, {len(entity_map)} entities")
    
    # Test with movie 1 (Toy Story)
    test_movie_id = "1"
    item_triples = fetch_item_triples(test_movie_id, KG_FINAL)
    
    print(f"\nOriginal triples for movie {test_movie_id}:")
    for i, triple in enumerate(item_triples, 1):
        print(f"  {i:2d}. {triple}")
    
    print(f"\nReadable triples for movie {test_movie_id}:")
    for i, triple in enumerate(item_triples, 1):
        readable = convert_triple_to_readable(triple, relation_map, entity_map)
        print(f"  {i:2d}. {readable}")

if __name__ == "__main__":
    #print(" if main name running..")
    test_readable_mapping()
    print("\n" + "="*60)
    print("Now running the main process...")
    print("="*60)
    main()
