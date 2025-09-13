# Movie Info Extractor for KG_version2

A simple Python script to extract all information about a movie from the knowledge graph by movie ID.

## Files

- `extract_movie_info.py` - Main extraction script
- `usage_examples.py` - Interactive examples and testing script
- `README_movie_extractor.md` - This documentation

## Usage

### Basic Usage
```bash
python extract_movie_info.py <movie_id>
```

### Examples
```bash
# Extract info for Toy Story (movie ID 1)
python extract_movie_info.py 1

# Extract info for GoldenEye (movie ID 10)
python extract_movie_info.py 10

# Interactive mode with examples
python usage_examples.py
```

## What the Script Shows

For each movie, the script displays:

1. **Basic Info**: Movie ID and title
2. **Direct Relations**: All direct relationships from the knowledge graph
   - Genres
   - Release year
   - Director
   - Actors
   - Country of origin
   - MPAA rating
   - Risky content references

3. **Content Advisory Details**: Detailed content warnings
   - Content type (violence_gore, sex_nudity, profanity, alcohol_drugs, frightening_scenes)
   - Severity level (Mild, Moderate, Severe)

4. **All KG Triples**: Complete list of knowledge graph relationships

## Movie ID Range

- Valid movie IDs: 1 to 3343
- Total movies in KG_version2: 3,343

## Example Output

```
============================================================
MOVIE INFORMATION
============================================================
ID: 1
Title: Toy Story
────────────────────────────────────────
DIRECT RELATIONS:
────────────────────────────────────────
movie_genre:
  • Animation (genre)
  • Children's (genre)
  • Comedy (genre)
movie_year:
  • 1995 (year)
directed_by:
  • John Lasseter (director)
has_actor:
  • Tom Hanks (director)
  • Tim Allen (actor)
  • Don Rickles (actor)
from_country:
  • United States (country)
has_mpaa_rating:
  • G (mpaa_rating)
has_risky_content:
  • risky_content_1_violence_gore (risky_content)
  • risky_content_1_frightening_scenes (risky_content)
────────────────────────────────────────
CONTENT ADVISORY DETAILS:
────────────────────────────────────────
• violence_gore (content_type) → Mild (severity_level)
• frightening_scenes (content_type) → Mild (severity_level)
────────────────────────────────────────
ALL KNOWLEDGE GRAPH TRIPLES:
────────────────────────────────────────
 1. Toy Story → movie_genre → Animation (genre)
 2. Toy Story → movie_year → 1995 (year)
 3. Toy Story → directed_by → John Lasseter (director)
 ... (more triples)
Total triples: 16
```

## Integration

This script is designed to work with:
- The clean KG_version2 knowledge graph
- The LLM explanation generation system
- Age appropriateness analysis workflows

## Dependencies

- Python 3.6+
- No external libraries required (uses only built-in modules)
- Requires KG_version2 files:
  - `entity_list.txt`
  - `relation_list.txt`
  - `kg_final.txt`
