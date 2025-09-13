#!/usr/bin/env python3
"""
LLM Age Appropriateness Explanations for KG_version2
===================================================

Generates age appropriateness explanations for recommended items using Llama-3-70B-Instruct.
Updated to work with the clean KG_version2 structure with proper semantic relationships.

Usage: python generate_llm_explanations_v2.py [user_id]
Example: python generate_llm_explanations_v2.py 1
"""

import os
import json
import requests
import sys
from typing import List, Dict, Tuple
from datetime import datetime

# Configuration
MODEL_NAME = "llama3-70b-8192"
GROQ_TOKEN = ''  # Add your API key here
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

class KGV2ExplanationGenerator:
    def __init__(self, kg_dir: str = '.'):
        self.kg_dir = kg_dir
        self.entities = {}  # entity_id → (type, name)
        self.relations = {}  # relation_id → relation_name
        self.kg_relations = []  # [(subject, relation, object)]
        
        # Load user profiles from actual JSON file
        self.user_profiles = self.load_user_profiles()
        
        # Path to candidate recommendation files
        self.recommendations_dir = os.path.join(
            os.path.dirname(self.kg_dir), 
            'trained_models', 
            'recommendations'
        )
        
        self.load_data()
    
    def load_data(self):
        """Load entity list, relation mappings, and KG"""
        print(f"Loading KG_version2 data from: {self.kg_dir}")
        
        # Load entities
        entity_file = os.path.join(self.kg_dir, 'entity_list.txt')
        with open(entity_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split('\t')
                    if len(parts) >= 3:
                        entity_id = int(parts[0])
                        entity_type = parts[1]
                        entity_name = parts[2]
                        self.entities[entity_id] = (entity_type, entity_name)
        
        # Load relations
        relation_file = os.path.join(self.kg_dir, 'relation_list.txt')
        with open(relation_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split('\t')
                    if len(parts) >= 2:
                        rel_id = int(parts[0])
                        rel_name = parts[1]
                        self.relations[rel_id] = rel_name
        
        # Load KG relations
        kg_file = os.path.join(self.kg_dir, 'kg_final.txt')
        with open(kg_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split()
                    if len(parts) >= 3:
                        subj = int(parts[0])
                        rel = int(parts[1])
                        obj = int(parts[2])
                        self.kg_relations.append((subj, rel, obj))
        
        print(f"Loaded {len(self.entities)} entities, {len(self.relations)} relations, {len(self.kg_relations)} KG triples")
    
    def get_entity_info(self, entity_id: int) -> str:
        """Get human-readable entity information"""
        if entity_id in self.entities:
            entity_type, entity_name = self.entities[entity_id]
            return f"{entity_name}"  # Just the name for cleaner RDF
        return f"Unknown_Entity_{entity_id}"
    
    def get_relation_name(self, rel_id: int) -> str:
        """Get human-readable relation name"""
        return self.relations.get(rel_id, f"relation_{rel_id}")
    
    def extract_movie_triples(self, movie_id: int) -> List[str]:
        """Extract all triples related to a movie in readable RDF format"""
        triples = []
        movie_name = self.get_entity_info(movie_id)
        
        # Find all direct relations from movie
        risky_content_entities = []
        
        for subj, rel, obj in self.kg_relations:
            if subj == movie_id:
                rel_name = self.get_relation_name(rel)
                obj_name = self.get_entity_info(obj)
                
                triples.append(f'"{movie_name}" {rel_name} "{obj_name}"')
                
                # Collect risky_content entities for further traversal
                if rel_name == 'has_risky_content':
                    risky_content_entities.append(obj)
        
        # Follow risky_content entities to get content types and severity levels
        for risky_content_id in risky_content_entities:
            risky_content_name = self.get_entity_info(risky_content_id)
            
            for subj, rel, obj in self.kg_relations:
                if subj == risky_content_id:
                    rel_name = self.get_relation_name(rel)
                    obj_name = self.get_entity_info(obj)
                    
                    triples.append(f'"{risky_content_name}" {rel_name} "{obj_name}"')
        
        return triples
    
    def user_profile_to_rdf(self, user: Dict) -> List[str]:
        """Convert user profile to RDF triples"""
        triples = []
        user_id = user['user_id']
        for k, v in user.items():
            if k == 'user_id':
                continue
            triples.append(f'"user_{user_id}" has_{k} "{v}"')
        return triples
    
    def format_prompt(self, user_rdf: List[str], item_rdf: List[str], prompt_type: str) -> str:
        """Format the prompt for different types"""
        
        user_section = "User profile RDF triples:\n" + '\n'.join(user_rdf)
        item_section = "Item RDF triples:\n" + '\n'.join(item_rdf)
        
        base_prompt = f"{user_section}\n\n{item_section}\n\n"
        
        if prompt_type == 'zero-shot':
            instruction = "Explain if this movie is age appropriate for the user based on the RDF data provided."
            
        elif prompt_type == 'few-shot':
            examples = '''Example 1:
User profile RDF triples:
"user_1" has_age "8"
"user_1" has_gender "M"
"user_1" has_age_group "Child"

Item RDF triples:
"Toy Story" movie_genre "Animation"
"Toy Story" movie_genre "Children's"
"Toy Story" has_mpaa_rating "G"
"risky_content_1_violence_gore" has_content_type "violence_gore"
"risky_content_1_violence_gore" has_severity_level "Mild"

Explanation: This movie is highly age appropriate for an 8-year-old child. It has a G rating, is categorized as children's animation, and contains only mild violence/gore content which is suitable for young viewers.

Example 2:
User profile RDF triples:
"user_2" has_age "15"
"user_2" has_gender "F"
"user_2" has_age_group "Teen"

Item RDF triples:
"GoldenEye" movie_genre "Action"
"GoldenEye" has_mpaa_rating "PG-13"
"risky_content_10_violence_gore" has_content_type "violence_gore"
"risky_content_10_violence_gore" has_severity_level "Moderate"
"risky_content_10_sex_nudity" has_content_type "sex_nudity"
"risky_content_10_sex_nudity" has_severity_level "Moderate"

Explanation: This movie is age appropriate for a 15-year-old teen. The PG-13 rating is suitable for teens, and while it contains moderate violence and some sexual content, these are within acceptable limits for teenagers.

'''
            instruction = "Now, based on these examples, explain if this movie is age appropriate for the user:"
            base_prompt = examples + "\n" + base_prompt + instruction
            
        elif prompt_type == 'chain-of-thought':
            instruction = """Analyze this step by step:
1. First, identify the user's age group and any relevant characteristics
2. Then, examine the movie's MPAA rating and genre
3. Next, review any content advisory information (violence, sexual content, etc.)
4. Finally, determine if the content is appropriate for this user's age group and explain your reasoning"""
            
        else:
            instruction = "Explain if this movie is age appropriate for the user."
        
        return base_prompt + instruction
    
    def run_llm(self, prompt: str) -> str:
        """Send prompt to Groq API and get response"""
        headers = {
            'Authorization': f'Bearer {GROQ_TOKEN}',
            'Content-Type': 'application/json'
        }
        
        data = {
            'model': MODEL_NAME,
            'messages': [
                {'role': 'user', 'content': prompt}
            ],
            'max_tokens': 1000,
            'temperature': 0.1
        }
        
        try:
            response = requests.post(GROQ_API_URL, headers=headers, json=data)
            response.raise_for_status()
            result = response.json()
            return result['choices'][0]['message']['content']
        except Exception as e:
            return f"Error calling LLM API: {str(e)}"
    
    def generate_explanations_for_user(self, user_id: int) -> Dict:
        """Generate explanations for all candidate movies for a user"""
        
        # Get user profile
        user = next((u for u in self.sample_users if u['user_id'] == user_id), None)
        if not user:
            print(f"User {user_id} not found")
            return {}
        
        # Get candidate movies
        candidate_movies = self.sample_candidates.get(user_id, [])
        if not candidate_movies:
            print(f"No candidate movies for user {user_id}")
            return {}
        
        print(f"\nGenerating explanations for User {user_id}")
        print(f"User profile: {user}")
        print(f"Candidate movies: {candidate_movies}")
        
        results = {
            'user': user,
            'explanations': []
        }
        
        user_rdf = self.user_profile_to_rdf(user)
        
        for movie_id in candidate_movies:
            print(f"\n{'='*60}")
            print(f"Processing Movie ID: {movie_id}")
            
            # Get movie triples
            movie_triples = self.extract_movie_triples(movie_id)
            if not movie_triples:
                print(f"No triples found for movie {movie_id}")
                continue
            
            movie_name = self.get_entity_info(movie_id)
            print(f"Movie: {movie_name}")
            print(f"Found {len(movie_triples)} triples")
            
            movie_result = {
                'movie_id': movie_id,
                'movie_name': movie_name,
                'user_rdf': user_rdf,
                'movie_rdf': movie_triples,
                'explanations': {}
            }
            
            # Generate explanations for each prompt type
            prompt_types = ['zero-shot', 'few-shot', 'chain-of-thought']
            
            for prompt_type in prompt_types:
                print(f"\nGenerating {prompt_type} explanation...")
                
                prompt = self.format_prompt(user_rdf, movie_triples, prompt_type)
                explanation = self.run_llm(prompt)
                
                movie_result['explanations'][prompt_type] = {
                    'prompt': prompt,
                    'explanation': explanation
                }
                
                # Print preview
                print(f"{prompt_type.upper()} Explanation Preview:")
                print(f"{explanation[:200]}...")
            
            results['explanations'].append(movie_result)
        
        return results
    
    def save_results(self, results: Dict, user_id: int):
        """Save results to files"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save JSON
        json_file = f"llm_explanations_user_{user_id}_{timestamp}.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to: {json_file}")
        
        # Save readable text summary
        txt_file = f"llm_explanations_user_{user_id}_{timestamp}.txt"
        with open(txt_file, 'w', encoding='utf-8') as f:
            f.write(f"LLM Age Appropriateness Explanations - User {user_id}\n")
            f.write(f"Generated: {datetime.now()}\n")
            f.write(f"{'='*80}\n\n")
            
            user = results['user']
            f.write(f"User Profile: {user}\n\n")
            
            for movie_data in results['explanations']:
                f.write(f"Movie: {movie_data['movie_name']} (ID: {movie_data['movie_id']})\n")
                f.write(f"{'-'*60}\n")
                
                for prompt_type, explanation_data in movie_data['explanations'].items():
                    f.write(f"\n{prompt_type.upper()} EXPLANATION:\n")
                    f.write(f"{explanation_data['explanation']}\n")
                
                f.write(f"\n{'='*80}\n\n")
        
        print(f"Text summary saved to: {txt_file}")
    
    def print_summary_table(self, results: Dict):
        """Print a summary table of all explanations"""
        print(f"\n{'='*100}")
        print(f"SUMMARY TABLE - User {results['user']['user_id']} Age Appropriateness Analysis")
        print(f"{'='*100}")
        
        user = results['user']
        print(f"User: {user['age']} years old, {user['gender']}, {user['age_group']}")
        print()
        
        # Table header
        print(f"{'Movie':<25} {'Rating':<8} {'Zero-Shot':<15} {'Few-Shot':<15} {'Chain-of-Thought':<15}")
        print(f"{'-'*25} {'-'*8} {'-'*15} {'-'*15} {'-'*15}")
        
        for movie_data in results['explanations']:
            movie_name = movie_data['movie_name'][:24]  # Truncate for table
            
            # Extract MPAA rating from movie RDF
            rating = "N/A"
            for triple in movie_data['movie_rdf']:
                if 'has_mpaa_rating' in triple:
                    rating = triple.split('"')[-2]  # Extract rating from quoted string
                    break
            
            # Extract appropriateness from each explanation (simple heuristic)
            appropriateness = {}
            for prompt_type, explanation_data in movie_data['explanations'].items():
                explanation = explanation_data['explanation'].lower()
                if 'appropriate' in explanation and 'not' not in explanation[:explanation.find('appropriate')]:
                    appropriateness[prompt_type] = "✓ Yes"
                elif 'not appropriate' in explanation or 'inappropriate' in explanation:
                    appropriateness[prompt_type] = "✗ No"
                else:
                    appropriateness[prompt_type] = "? Mixed"
            
            print(f"{movie_name:<25} {rating:<8} {appropriateness.get('zero-shot', 'N/A'):<15} {appropriateness.get('few-shot', 'N/A'):<15} {appropriateness.get('chain-of-thought', 'N/A'):<15}")

def main():
    if len(sys.argv) > 1:
        try:
            user_id = int(sys.argv[1])
        except ValueError:
            print("Error: User ID must be an integer")
            return
    else:
        user_id = 1  # Default user
    
    print(f"LLM Age Appropriateness Explanation Generator for KG_version2")
    print(f"{'='*80}")
    
    # Initialize generator
    generator = KGV2ExplanationGenerator()
    
    # Generate explanations
    results = generator.generate_explanations_for_user(user_id)
    
    if results:
        # Save results
        generator.save_results(results, user_id)
        
        # Print summary table
        generator.print_summary_table(results)
        
        print(f"\n✅ Successfully generated explanations for User {user_id}")
        print(f"   Processed {len(results['explanations'])} movies")
        print(f"   Generated {len(results['explanations']) * 3} total explanations")
    else:
        print(f"❌ Failed to generate explanations for User {user_id}")

if __name__ == "__main__":
    main()
